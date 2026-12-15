"""Actual Pyro TraceGraph_ELBO + SGD, isolated parameter stores and full checkpoints."""
import copy
import math
from contextlib import contextmanager
from pathlib import Path

import pyro
from pyro.infer import SVI, TraceGraph_ELBO
import torch

from .config import Config
from .models import BayesianDetector

TEMPORAL_PREFIX = "temporal_encoder."


def load_torch(path, device="cpu"):
    # Checkpoints are trusted local artifacts; modern torch changed weights_only's default.
    try:
        return torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=device)


class Engine:
    def __init__(self, config):
        self.config = config.validate()
        self.device = torch.device(config.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.detector = BayesianDetector(config).to(self.device)
        self.store = {"params": {}, "constraints": {}}
        clip = (None if config.gradient_clip_norm_per_tensor is None else
                {"clip_norm": float(config.gradient_clip_norm_per_tensor)})
        # Pyro applies this norm limit to EACH parameter tensor, not one global norm.
        def optim_args(param_name):
            # Pyro passes normalized names, e.g. "temporal_encoder.blocks.0.net.0.weight".
            # Only the temporal encoder may use its own rate; the BNN head always uses learning_rate.
            lr = config.learning_rate
            if config.temporal_learning_rate is not None and param_name.startswith(TEMPORAL_PREFIX):
                lr = float(config.temporal_learning_rate)
            return {"lr": lr, "momentum": 0.0, "weight_decay": 0.0}

        self.optimizer = pyro.optim.ExponentialLR({
            "optimizer": torch.optim.SGD,
            "optim_args": optim_args,
            "gamma": config.lr_gamma,
        }, clip_args=clip)
        self.elbo = TraceGraph_ELBO(num_particles=config.elbo_particles)
        self.svi = SVI(self.objective_model, self.objective_guide, self.optimizer, loss=self.elbo)
        self.updates = 0
        self.scheduler_steps = 0

    @contextmanager
    def active(self):
        with pyro.get_param_store().scope(self.store):
            yield

    def objective_scale(self, x, total_size=None):
        """Scale ALL model/guide log probabilities, preserving likelihood/KL ratio."""
        if self.config.elbo_reduction == "sum":
            return 1.0
        size = (len(x) if total_size is None else total_size) if self.config.loss_scaling == "dataset_plate" else len(x)
        if type(size) is not int or size < len(x) or size < 1:
            raise ValueError("ELBO normalization requires a positive integer full observation count")
        return 1.0 / size

    def objective_model(self, x, target, total_size=None, indices=None):
        with pyro.poutine.scale(scale=self.objective_scale(x, total_size)):
            return self.detector.model(x, target, total_size, indices)

    def objective_guide(self, x, target, total_size=None, indices=None):
        with pyro.poutine.scale(scale=self.objective_scale(x, total_size)):
            return self.detector.guide(x, target, total_size, indices)

    def step(self, x, target, total_size=None, indices=None):
        self.detector.train()
        with self.active():
            loss = self.svi.step(x.to(self.device), target.to(self.device), total_size,
                                 None if indices is None else indices.to(self.device))
        if not math.isfinite(loss) or any(not torch.isfinite(p).all() for p in self.detector.parameters()):
            raise FloatingPointError("Nonfinite ELBO or parameter: inspect source-style initialization/scaling")
        # Diagnose floating-point underflow, without clamping or changing q.
        with torch.no_grad():
            if any(not (torch.nn.functional.softplus(rho) > 0).all() for rho in self.detector.head.rhos.values()):
                raise FloatingPointError("Nonpositive Gaussian guide scale; no automatic clipping or repair applied")
        self.updates += 1
        return loss

    def finish_epoch(self, epoch):
        if self.config.lr_gamma < 1 and epoch % self.config.lr_step_epochs == 0:
            with self.active():
                self.optimizer.step()
            self.scheduler_steps += 1

    def learning_rates(self):
        return sorted({float(o.optimizer.param_groups[0]["lr"]) for o in self.optimizer.optim_objs.values()})

    def learning_rates_by_group(self):
        """Actual SGD rates: {"bnn_head": [...], "temporal_encoder": [...]} (other trainable modules as named)."""
        groups = {}
        with self.active():
            store = pyro.get_param_store()
            for param, optim in self.optimizer.optim_objs.items():
                name = store.param_name(param).replace("$$$", ".")
                group = ("temporal_encoder" if name.startswith(TEMPORAL_PREFIX) else
                         "bnn_head" if name.startswith("variational_head.") else name.split(".")[0])
                groups.setdefault(group, set()).add(float(optim.optimizer.param_groups[0]["lr"]))
        return {k: sorted(v) for k, v in sorted(groups.items())}

    def loss_per_observation(self, loss, batch_size, total_size):
        """SVI already returns a mean under per_observation: NEVER divide it twice."""
        if self.config.elbo_reduction == "per_observation":
            return loss
        return loss / (total_size if self.config.loss_scaling == "dataset_plate" else batch_size)

    def evaluate_dataset(self, loader, total_size, seed=100):
        """Same q draw per batch; B/N weighting counts global KL once at fixed q."""
        value, seen = 0., []
        for x, target, indices in loader:
            loss = self.evaluate_loss(x, target, total_size, indices, seed)
            value += self.loss_per_observation(loss, len(x), total_size) * len(x) / total_size
            seen.extend(indices.tolist())
        if sorted(seen) != list(range(total_size)):
            raise ValueError("Evaluation must visit each observation exactly once")
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite aggregate validation objective")
        return value

    @torch.no_grad()
    def evaluate_loss(self, x, target, total_size=None, indices=None, seed=100):
        self.detector.eval()
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), self.active():
            torch.manual_seed(seed)
            return self.svi.evaluate_loss(x.to(self.device), target.to(self.device), total_size,
                                          None if indices is None else indices.to(self.device))

    @torch.no_grad()
    def predict(self, x, draws=None, seed=101, return_draws=False):
        """Batched scoring uses SAME sampled weight sets for every call with the same seed."""
        draws = self.config.prediction_draws if draws is None else draws
        if type(draws) is not int or draws < 1:
            raise ValueError("At least one posterior draw is required")
        self.detector.eval()
        x = x.to(self.device)
        features = self.detector.encode(x)
        samples = []
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), self.active():
            torch.manual_seed(seed)
            for _ in range(draws):
                weights = self.detector.guide(None, None)
                samples.append(self.detector.head(features, weights))
        outputs = torch.stack(samples)
        # Empirical mixture moment, denominator S. S=1 gives zero, NOT a
        # measured zero epistemic uncertainty. Observation variance remains.
        result = {"posterior_mean": outputs.mean(0), "posterior_variance": outputs.var(0, unbiased=False)}
        if self.config.target_value is not None:
            sigma = self.config.observation_precision ** -0.5
            target = outputs.new_tensor(float(self.config.target_value))
            terms = torch.distributions.Normal(outputs, sigma).log_prob(target)
            result["predictive_log_density"] = torch.logsumexp(terms, 0) - math.log(draws)
            result["total_predictive_variance"] = result["posterior_variance"] + sigma ** 2
            result["moment_matched_log_density"] = torch.distributions.Normal(
                result["posterior_mean"], result["total_predictive_variance"].sqrt()).log_prob(target)
        name = "posterior_mean" if self.config.score_kind == "mean_output" else self.config.score_kind
        if name not in result:
            raise ValueError("Predictive log density requires an explicit constant evaluation target")
        result["genuine_score"] = result[name]
        if any(not torch.isfinite(v).all() for v in result.values()):
            raise FloatingPointError("Nonfinite posterior prediction")
        if return_draws:
            result["draws"] = outputs
        return {k: v.cpu() for k, v in result.items()}

    def save(self, path, metadata=None):
        path = Path(path)
        with self.active():
            payload = {"format_version": 2, "config": self.config.to_dict(),
                       "detector": copy.deepcopy(self.detector.state_dict()),
                       "param_store": copy.deepcopy(pyro.get_param_store().get_state()),
                       "optimizer": copy.deepcopy(self.optimizer.get_state()),
                       "updates": self.updates, "scheduler_steps": self.scheduler_steps,
                       "metadata": metadata or {}, "torch_rng_state": torch.get_rng_state()}
        torch.save(payload, str(path))

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = load_torch(path, device)
        if checkpoint.get("format_version") not in (1, 2):
            raise ValueError("Not a Leyva rebuild checkpoint; legacy SVDD parameters cannot be reused")
        saved_config = dict(checkpoint["config"])
        # A legacy checkpoint missing a layout predates the paper-head default.
        saved_config.setdefault("layout", "author_stable")
        if checkpoint["format_version"] == 1:
            # Historical checkpoints optimized the SUM. Do not silently relabel them.
            saved_config.setdefault("elbo_reduction", "sum")
        elif "elbo_reduction" not in saved_config:
            raise ValueError("Checkpoint is missing its ELBO reduction convention")
        config = Config(**saved_config)
        config.device = device
        engine = cls(config)
        engine.detector.load_state_dict(checkpoint["detector"], strict=True)
        engine.store = checkpoint["param_store"]
        engine.optimizer.set_state(checkpoint["optimizer"])
        engine.updates = checkpoint["updates"]
        engine.scheduler_steps = checkpoint["scheduler_steps"]
        return engine, checkpoint["metadata"]

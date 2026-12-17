# Same-GPU training-cost estimate of Graph-FM (SpaceCast code): time per training sample (forward + backward +
# AdamW step, bf16 mixed precision, gradient checkpointing over the rollout as in Holmberg et al.) for a given
# rollout length H (--ar_steps_train). pl.Trainer is replaced by a stub whose .fit() runs N_REP timed batches.
# Combined with their schedule (250 epochs: 175 x H=1, 50 x H=1..4, 25 x H=4 + div. penalty, effective batch 32)
# this gives the A100-hours a full Graph-FM training would need. Output: JSON line + file in TIMING_OUT.
import sys, time, json, os
import torch
import pytorch_lightning as pl
from neural_lam import train_model

OUT = os.environ.get("TIMING_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "timing_same_gpu"))
N_WARM, N_REP = int(os.environ.get("N_WARM", 5)), int(os.environ.get("N_REP", 30))


class TimingTrainer:
    global_rank = 0

    def __init__(self, *a, **k):
        pass

    def fit(self, model, datamodule, ckpt_path=None):
        if ckpt_path:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["state_dict"], strict=False)
        dev = torch.device("cuda")
        model = model.to(dev).train()
        for name in ("boundary_mask", "interior_mask"):
            if hasattr(model, name) and torch.is_tensor(getattr(model, name)):
                setattr(model, name, getattr(model, name).to(dev))
        model.log_dict = lambda *a, **k: None          # Lightning logging needs a real trainer
        model.log = lambda *a, **k: None
        opt = model.configure_optimizers()
        if isinstance(opt, (list, tuple)):
            opt = opt[0]
        datamodule.setup("fit")
        loader = datamodule.train_dataloader()
        n_samples_epoch = len(loader.dataset)
        it = iter(loader)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        def one():
            nonlocal it
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader); batch = next(it)
            batch = [b.to(dev, non_blocking=True) if torch.is_tensor(b) else b for b in batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.training_step(batch)
            loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
            return int(batch[0].shape[0])

        for _ in range(N_WARM):
            one()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        n, t_data = 0, 0.0
        t0 = time.time()
        for _ in range(N_REP):
            n += one()
        torch.cuda.synchronize()
        dt = time.time() - t0
        a = model.args
        r = dict(model=type(model).__name__, ar_steps_train=a.ar_steps_train, batch=a.batch_size,
                 div_weight=getattr(a, "div_weight", 0), grad_checkpointing=a.grad_checkpointing,
                 s_per_sample=dt / n, samples_timed=n, train_samples_per_epoch=n_samples_epoch,
                 peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, gpu=torch.cuda.get_device_name(0))
        print("TRAINTIMING", json.dumps(r), flush=True)
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, f"train_{type(model).__name__}_H{a.ar_steps_train}_div{r['div_weight']}.json"), "w") as f:
            json.dump(r, f, indent=1)


pl.Trainer = TimingTrainer
train_model.pl.Trainer = TimingTrainer
train_model.main(sys.argv[1:])

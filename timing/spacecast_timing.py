# Same-GPU inference timing of the published Graph-FM / Graph-EFM checkpoints (SpaceCast code).
# Run from the spacecast repo dir with the same CLI as the evaluation (queue_spacecast_eval*.sh).
# pl.Trainer is replaced by a stub whose .test() times model.predict_step (one 1 s step, batch 1)
# and a 30-step rollout, in fp32 and bf16, on a real test batch. Output: JSON line + CSV.
import sys, time, json, os
import torch
import pytorch_lightning as pl
from neural_lam import train_model

OUT = os.environ.get("TIMING_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "timing_same_gpu"))
N_WARM, N_REP = 3, 10


class TimingTrainer:
    global_rank = 0

    def __init__(self, *a, **k):
        pass

    def test(self, model, datamodule, ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
        print("missing", len(missing), "unexpected", len(unexpected))
        dev = torch.device("cuda")
        model = model.to(dev).eval()
        datamodule.setup("test")
        batch = next(iter(datamodule.test_dataloader()))
        init, target, forcing, _ = [b.to(dev) if torch.is_tensor(b) else b for b in batch]
        for name in ("boundary_mask", "interior_mask"):
            if hasattr(model, name) and torch.is_tensor(getattr(model, name)):
                setattr(model, name, getattr(model, name).to(dev))
        n_par = sum(p.numel() for p in model.parameters())
        rows = []

        def timed(fn, n_rep=N_REP):
            for _ in range(N_WARM):
                fn()
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(n_rep):
                fn()
            torch.cuda.synchronize()
            return (time.time() - t0) / n_rep

        with torch.no_grad():
            for prec, bf16 in (("fp32", False), ("bf16", True)):
                torch.backends.cuda.matmul.allow_tf32 = bf16
                torch.backends.cudnn.allow_tf32 = bf16
                ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if bf16 else (lambda: torch.autocast("cuda", enabled=False))
                torch.cuda.reset_peak_memory_stats()

                def step():
                    with ctx():
                        model.predict_step(init[:, 1], init[:, 0], forcing[:, 0])

                def roll():
                    with ctx():
                        model.unroll_prediction(init, forcing[:, :30], target[:, :30])

                t_step = timed(step)
                t_roll = timed(roll, n_rep=3)
                r = dict(model=type(model).__name__, precision=prec, batch=int(init.shape[0]),
                         params=n_par, step_s=t_step, rollout30_s=t_roll,
                         peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                         gpu=torch.cuda.get_device_name(0))
                print("TIMING", json.dumps(r), flush=True)
                rows.append(r)
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, f"spacecast_{type(model).__name__}.json"), "w") as f:
            json.dump(rows, f, indent=1)


pl.Trainer = TimingTrainer
train_model.pl.Trainer = TimingTrainer
train_model.main(sys.argv[1:])

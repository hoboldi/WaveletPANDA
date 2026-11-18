"""Train a model on the tile task (benign / Gleason 3 / 4 / 5).

uv run python scripts/train.py configs/<run>.yaml           # start (over)
uv run python scripts/train.py configs/<run>.yaml resume    # continue from experiments/<name>/last.pt

Uses the config's `data` (training folds) and `model`, plus a `train` section
(epochs, batch_size, lr, weight_decay, num_workers, val_folds, val_samples; optional
accumulate: sum the gradients of that many batches per optimiser step, default 1;
optional patience: stop after that many epochs without a better validation balanced
accuracy, default off; lr_patience and lr_factor: ReduceLROnPlateau multiplies the lr by
lr_factor, default 0.1, once lr_patience + 1 epochs in a row bring no better value, default
2, of `lr_metric`: balanced_accuracy (default, the same metric) or loss (the class-balanced
val loss, smoother: it keeps falling while the balanced accuracy is flat). Only trainable parameters are optimised, so a frozen
backbone (`freeze: true`) trains just the linear head.

An epoch is one pass over every training tile, in a new random order. Benign tiles
outnumber the others (G5 is ~4 %), so the cross-entropy weights each class by
N / (num_classes · n_class) (`class_weights`): every class counts the same, as with
class-balanced sampling, but every tile is used once per epoch, instead of minority tiles
being repeated and most benign tiles never being drawn. Optional `samples_per_epoch: n`
trains on a fixed random subset of n training tiles instead (the same tiles every epoch,
drawn from `seed`): for debugging, e.g. overfitting 1 or 4 tiles, and quick runs, not for
the real runs.

Validation uses `val_samples` tiles of `val_folds`, a quarter per class (all of a class
if it has fewer), the same tiles every epoch and for every seed. Both losses are
class-balanced, the mean over classes of the mean cross-entropy of their tiles, so the
train and val curves are comparable; train balanced accuracy is measured on the fly
(with augmentation, the weights changing during the epoch). Val accuracy is weighted
by the class frequencies of all tiles of `val_folds`, so it estimates plain accuracy
there. With `epoch0: true` it first scores the untrained model on the validation tiles
and logs that as epoch 0 (reported only, never saved). Saves experiments/<name>/model.pt
(best validation balanced accuracy, all weights), config.yaml and history.yaml: per epoch
the lr, train loss, train balanced accuracy, val loss, val accuracy and val balanced
accuracy (scripts/test.py plots it).

Optional `seed` (default 0) seeds the weights of new layers, the subset and the tile order;
the validation tiles are the same for every seed (Implementation Invariance,
src/evaluation/consistency.py). Optional `random_labels: true` is the Data Randomization
Check of Adebayo et al. (2018, src/evaluation/contrastivity.py): the training tiles (use
`samples_per_epoch` for a subset) get their labels permuted once, are seen without
augmentation, and training stops once the training accuracy reaches `stop_train_accuracy`
(default 0.95), i.e. the model has memorised the random labels. Validation is at chance
then, so the last epoch is saved and there is no early stopping or lr schedule.

Resuming: experiments/<name>/last.pt holds the weights, optimiser, lr schedule, position in
the epoch and best score so far. It is written after every epoch, every `save_minutes`
(default 30) minutes within an epoch (with a progress line in the log), and when the run is
stopped with `kill <python pid>` (SIGTERM) or Ctrl-C: it then finishes the current optimiser
step (up to `accumulate` batches), saves and exits with 128 + the signal number. `resume`
goes on from there with the config given; a new start removes an old last.pt. The tiles of
each epoch are drawn from (seed, epoch), so a resumed epoch goes on with the same tiles;
augmentation draws differ from an uninterrupted run.
"""
import shutil
import signal
import sys
import time
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data import build_dataset
from src.data.tiles import LABELS
from src.models import build_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def labels_of(tiles) -> torch.Tensor:
    return torch.tensor(tiles.cells.label.map(LABELS).values)


def class_weights(tiles, num_classes) -> torch.Tensor:
    """N / (num_classes · n_class): with these weights the cross-entropy counts every class the same."""
    counts = torch.bincount(labels_of(tiles), minlength=num_classes)
    return len(tiles) / (num_classes * counts.clamp(min=1).float())


def confusion_of(y, pred, num_classes) -> torch.Tensor:
    return torch.bincount(y * num_classes + pred, minlength=num_classes ** 2).view(num_classes, -1)


def balanced_accuracy(confusion) -> float:
    """Mean recall over the classes that occur (rows = true class)."""
    counts = confusion.sum(1)
    return (confusion.diag()[counts > 0] / counts[counts > 0]).mean().item()


def evaluate(model, loader, device, num_classes):
    """Accuracy, balanced accuracy (mean per-class recall), the confusion matrix and the
    class-balanced cross-entropy (mean over classes of the mean loss of their tiles)."""
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    loss = torch.zeros(num_classes, dtype=torch.float64)
    model.eval()
    with torch.no_grad():
        for x, y, _ in loader:
            logits = model(x.to(device)).float().cpu()
            loss += torch.bincount(y, nn.functional.cross_entropy(logits, y, reduction="none").double(),
                                   minlength=num_classes)
            confusion += confusion_of(y, logits.argmax(1), num_classes)
    counts = confusion.sum(1)
    return ((confusion.diag().sum() / confusion.sum()).item(), balanced_accuracy(confusion), confusion,
            (loss[counts > 0] / counts[counts > 0]).mean().item())


if __name__ == "__main__":
    config_path = Path(sys.argv[1])
    resume = sys.argv[2:] == ["resume"]
    cfg = yaml.safe_load(config_path.read_text())
    train = cfg["train"]
    out = PROJECT_ROOT / "experiments" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    if resume and not last.exists():
        sys.exit(f"nothing to resume: {last} does not exist")
    shutil.copy(config_path, out / "config.yaml")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    seed = train.get("seed", 0)
    random_labels = train.get("random_labels", False)

    num_classes = cfg["model"]["num_classes"]

    train_set = build_dataset(**cfg["data"], augment=not random_labels)
    if train.get("samples_per_epoch"):  # a fixed subset, for debugging and quick runs
        train_set.cells = train_set.cells.sample(n=train["samples_per_epoch"], random_state=seed).reset_index(drop=True)
    if random_labels:
        train_set.cells["label"] = train_set.cells.label.sample(frac=1, random_state=seed + 1).to_numpy()
    weight = class_weights(train_set, num_classes).to(device)

    val_set = build_dataset(**{**cfg["data"], "folds": train["val_folds"]})
    val_labels = labels_of(val_set)
    prior = torch.bincount(val_labels, minlength=num_classes) / len(val_labels)
    g = torch.Generator().manual_seed(0)
    val_tiles = []
    for c in range(num_classes):
        of_class = (val_labels == c).nonzero()[:, 0]
        val_tiles += of_class[torch.randperm(len(of_class), generator=g)[:train["val_samples"] // num_classes]].tolist()
    val_loader = DataLoader(Subset(val_set, sorted(val_tiles)), train["batch_size"],  # sorted: slide by slide
                            num_workers=train["num_workers"])

    def validate():
        """Val accuracy (weighted to the val folds' class frequencies), balanced accuracy, confusion, loss."""
        _, balanced, confusion, loss = evaluate(model, val_loader, device, num_classes)
        recall = confusion.diag() / confusion.sum(1).clamp(min=1)
        return (prior * recall).sum().item(), balanced, confusion, loss

    if seed:
        torch.manual_seed(seed)

    model = build_model(**cfg["model"]).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=train["lr"], weight_decay=train["weight_decay"])
    lr_metric = train.get("lr_metric", "balanced_accuracy")  # or "loss": the val loss, smoother
    if lr_metric not in ("balanced_accuracy", "loss"):
        sys.exit(f"lr_metric must be balanced_accuracy or loss, not {lr_metric!r}")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min" if lr_metric == "loss" else "max", factor=train.get("lr_factor", 0.1),
        patience=train.get("lr_patience", 2))

    accumulate = train.get("accumulate", 1)
    patience = train.get("patience")
    save_seconds = 60 * train.get("save_minutes", 30)

    # where training stands; last.pt holds exactly this plus the model, optimiser and scheduler
    no_totals = (0.0, 0.0, [[0] * num_classes for _ in range(num_classes)])  # weighted loss, weights, confusion
    pos = {"epoch": 0, "batch": 0, "totals": no_totals, "best": -1.0, "best_epoch": 0, "finished": False,
           "history": []}

    def save():
        torch.save({**pos, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state()}, out / "last.tmp")
        (out / "last.tmp").replace(last)  # never a half-written last.pt

    if resume:
        state = torch.load(last, map_location=device)
        model.load_state_dict(state.pop("model"))
        optimizer.load_state_dict(state.pop("optimizer"))
        scheduler.load_state_dict(state.pop("scheduler"))
        torch.set_rng_state(state.pop("rng").cpu())
        pos.update(state)
        del state
        if pos["finished"]:
            print(f"{cfg['name']} already finished: best val balanced accuracy {pos['best']:.3f} (epoch {pos['best_epoch']})")
            sys.exit(0)
        print(f"resumed at epoch {pos['epoch'] + 1}, batch {pos['batch']}, best so far "
              f"{pos['best']:.3f} (epoch {pos['best_epoch']})", flush=True)
    else:
        last.unlink(missing_ok=True)
        (out / "history.yaml").unlink(missing_ok=True)
        if train.get("epoch0"):
            accuracy, balanced, _, val_loss = validate()
            print(f"epoch 0: before training, val loss {val_loss:.3f}, val accuracy {accuracy:.3f}, "
                  f"balanced accuracy {balanced:.3f}", flush=True)

    stop = []  # set by kill / Ctrl-C; acted on after the next optimiser step
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda s, _: stop.append(s))

    def stop_now():
        save()
        print(f"stopped by signal {stop[0]} at epoch {pos['epoch'] + 1}, batch {pos['batch']}; "
              f"saved {last.name}, continue with: resume", flush=True)
        sys.exit(128 + stop[0])

    saved_at = time.time()
    for epoch in range(pos["epoch"], train["epochs"]):
        g = torch.Generator().manual_seed(1000 * seed + epoch)
        order = torch.randperm(len(train_set), generator=g).tolist()
        n_batches = -(-len(order) // train["batch_size"])
        skip = pos["batch"]
        loader = DataLoader(train_set, train["batch_size"], sampler=order[skip * train["batch_size"]:],
                            num_workers=train["num_workers"])
        total, weights, train_confusion = pos["totals"]
        train_confusion = torch.tensor(train_confusion)
        model.train()
        optimizer.zero_grad()
        for i, (x, y, _) in enumerate(loader, start=skip):
            logits = model(x.to(device))
            w = weight[y.to(device)]
            weighted = (w * nn.functional.cross_entropy(logits, y.to(device), reduction="none")).sum()
            (weighted / w.sum() / accumulate).backward()  # = nn.CrossEntropyLoss(weight=weight)
            total += weighted.item()
            weights += w.sum().item()
            train_confusion += confusion_of(y, logits.argmax(1).cpu(), num_classes)
            if (i + 1) % accumulate == 0:
                optimizer.step()
                optimizer.zero_grad()
                if stop or time.time() - saved_at > save_seconds:
                    pos.update(batch=i + 1, totals=(total, weights, train_confusion.tolist()))
                    if stop:
                        stop_now()
                    save()
                    saved_at = time.time()
                    print(f"  epoch {epoch + 1}: batch {i + 1}/{n_batches}, train loss {total / weights:.3f}, "
                          f"saved {last.name} {time.strftime('%H:%M')}", flush=True)
        accuracy, balanced, confusion, val_loss = validate()
        train_balanced = balanced_accuracy(train_confusion)
        train_accuracy = (train_confusion.diag().sum() / train_confusion.sum()).item()
        lr = optimizer.param_groups[0]["lr"]  # the lr this epoch was trained with (the scheduler steps below)
        print(f"epoch {epoch + 1}: lr {lr:.1e}, train loss {total / weights:.3f}, "
              f"train balanced accuracy {train_balanced:.3f}, val loss {val_loss:.3f}, val accuracy {accuracy:.3f}, "
              f"balanced accuracy {balanced:.3f}", flush=True)
        pos["history"].append({"epoch": epoch + 1, "lr": lr, "train_loss": round(total / weights, 4),
                               "train_balanced_accuracy": round(train_balanced, 4), "val_loss": round(val_loss, 4),
                               "val_accuracy": round(accuracy, 4), "val_balanced_accuracy": round(balanced, 4)})
        (out / "history.yaml").write_text(yaml.safe_dump(pos["history"], sort_keys=False))
        if random_labels:
            torch.save(model.state_dict(), out / "model.pt")
            pos.update(best=balanced, best_epoch=epoch + 1)
            if train_accuracy >= train.get("stop_train_accuracy", 0.95):
                print(f"memorised: train accuracy {train_accuracy:.3f}")
                pos["finished"] = True
        else:
            scheduler.step(val_loss if lr_metric == "loss" else balanced)
            if balanced > pos["best"]:
                pos.update(best=balanced, best_epoch=epoch + 1)
                torch.save(model.state_dict(), out / "model.pt")
            elif patience is not None and epoch + 1 - pos["best_epoch"] >= patience:
                print(f"early stop: no better balanced accuracy for {patience} epochs")
                pos["finished"] = True
        pos.update(epoch=epoch + 1, batch=0, totals=no_totals)
        pos["finished"] = pos["finished"] or epoch + 1 == train["epochs"]
        save()
        saved_at = time.time()
        if pos["finished"]:
            break
        if stop:
            stop_now()
    print(f"best val balanced accuracy {pos['best']:.3f} (epoch {pos['best_epoch']}); "
          f"confusion (rows true benign/G3/G4/G5) of last epoch:\n{confusion}")

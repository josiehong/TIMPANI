import numpy as np
import time
import torch
import torch.nn as nn
from torch.optim import AdamW, LBFGS
from torch.optim.lr_scheduler import ReduceLROnPlateau

from .base_trainer import baseTrainer


class tlTrainer(baseTrainer):
    """
    Transfer learning trainer supporting scratch training, feature extraction, and fine-tuning.
    Trains on training set and validates on validation set with normalized losses.
    """

    def __init__(self, net, cuda, config={}):
        super().__init__(net, cuda, config)
        defaults = {
            "adam_lr": 1e-4,
            "adam_weight_decay": 0.01,
            "lbfgs_lr": 1,
            "lbfgs_max_iter": 1,
            "early_stopping_patience": 30,
            "scheduler_patience": 20,
            "scheduler_factor": 0.1,
            "scheduler_min_lr": 1e-6,
        }
        self.config = {**defaults, **config}

    def _setup_transfer_learning(self, method, source_path):
        if method == "scratch":
            return
        if not source_path:
            raise ValueError(
                "Source path required for fine-tuning or feature extraction"
            )

        self.load(source_path)
        if method == "feature":
            for param in self.model.encoder.parameters():
                param.requires_grad = False
            # Frozen backbone => deterministic feature extractor (dropout off).
            self.model.encoder.eval()
            self._encoder_frozen = True



    def _train_adam(
        self,
        train_loader,
        val_loader,
        loss_fn,
        mean,
        std,
        save_path,
        max_epochs,
        verbose,
        log_file=None,
        log_prefix=None,
    ):
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config["adam_lr"],
            weight_decay=self.config["adam_weight_decay"],
        )
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=self.config["scheduler_factor"],
            patience=self.config["scheduler_patience"],
            min_lr=self.config["scheduler_min_lr"],
        )

        train_size = len(train_loader.dataset)
        val_size = len(val_loader.dataset)

        # Get validation labels
        dataset = val_loader.dataset
        val_y = (
            dataset.label
            if hasattr(dataset, "label")
            else dataset.dataset.label[dataset.indices]
        )

        log_file, log_writer, prefix, own_file = self._setup_log(
            save_path,
            ["epoch", "elapsed_sec", "epoch_sec", "train_loss", "val_loss", "lr"],
            log_file=log_file,
            log_prefix=log_prefix,
        )

        val_log = np.zeros(max_epochs)
        patience_counter = 0
        training_start_time = time.time()

        for epoch in range(max_epochs):
            self.model.train()
            if getattr(self, "_encoder_frozen", False):
                self.model.encoder.eval()
            epoch_start = time.time()

            epoch_train_losses = []
            for batch in train_loader:
                inputs = [b.to(self.device) for b in batch[:-1]]
                labels = ((batch[-1] - mean) / std).to(self.device, dtype=torch.float32)

                preds = self.model(*inputs)
                loss = loss_fn(preds, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_train_losses.append(loss.detach().item())

            train_loss = np.mean(epoch_train_losses)

            # Validation
            val_preds = self.inference(val_loader, mean, std)
            val_loss = (
                loss_fn(
                    torch.FloatTensor((val_preds - mean) / std),
                    torch.FloatTensor((val_y - mean) / std),
                )
                .detach()
                .cpu()
                .numpy()
            )

            scheduler.step(val_loss)
            val_log[epoch] = val_loss

            lr = optimizer.param_groups[-1]["lr"]
            epoch_sec = time.time() - epoch_start
            elapsed_sec = time.time() - training_start_time

            if prefix:
                log_writer.writerow(
                    prefix
                    + [
                        epoch + 1,
                        f"{elapsed_sec:.1f}",
                        f"{epoch_sec:.1f}",
                        train_loss,
                        val_loss,
                        "",
                        "",
                        lr,
                    ]
                )
            else:
                log_writer.writerow(
                    [
                        epoch + 1,
                        f"{elapsed_sec:.1f}",
                        f"{epoch_sec:.1f}",
                        train_loss,
                        val_loss,
                        lr,
                    ]
                )
            log_file.flush()

            if verbose:
                print(
                    f"[{epoch+1}/{max_epochs}] train={train_loss:.4f} val={val_loss:.4f} "
                    f"lr={lr:.2e} {epoch_sec:.1f}s"
                )

            if np.argmin(val_log[: epoch + 1]) == epoch:
                torch.save(self.model.state_dict(), save_path)
                patience_counter = 0
            elif (
                np.argmin(val_log[: epoch + 1])
                <= epoch - self.config["early_stopping_patience"]
            ):
                break
            else:
                patience_counter += 1

        print(f"--- Done. {epoch + 1} epochs, best val={np.min(val_log[:epoch+1]):.4f}")
        if own_file is not None:
            own_file.close()

        self.load(save_path)  # Make sure self.model is the best model

    def _train_lbfgs(
        self,
        train_loader,
        loss_fn,
        mean,
        std,
        save_path,
        max_epochs,
        log_file=None,
        log_prefix=None,
    ):
        for batch in train_loader:
            inputs = [b.to(self.device) for b in batch[:-1]]
            labels = ((batch[-1] - mean) / std).to(self.device, dtype=torch.float32)
            break

        def closure():
            optimizer.zero_grad()
            preds = self.model(*inputs)
            loss = loss_fn(preds, labels)
            loss += 1e-5 * sum(p.square().sum() for p in self.model.parameters())
            loss.backward()
            return loss

        optimizer = LBFGS(
            self.model.parameters(),
            lr=self.config["lbfgs_lr"],
            max_iter=self.config["lbfgs_max_iter"],
        )

        log_file, log_writer, prefix, own_file = self._setup_log(
            save_path,
            ["iter", "elapsed_sec", "train_loss", "lr"],
            log_file=log_file,
            log_prefix=log_prefix,
        )

        val_log = np.zeros(max_epochs)
        training_start_time = time.time()
        for epoch in range(max_epochs):
            self.model.train()
            if getattr(self, "_encoder_frozen", False):
                self.model.encoder.eval()
            optimizer.step(closure)

            train_loss = closure().detach().cpu().numpy()
            train_loss = 1e5 if np.isnan(train_loss) else train_loss

            val_log[epoch] = train_loss
            elapsed = f"{time.time() - training_start_time:.1f}"
            lr = optimizer.param_groups[0]["lr"]

            if prefix:
                log_writer.writerow(
                    prefix + [epoch + 1, elapsed, "", train_loss, "", "", "", lr]
                )
            else:
                log_writer.writerow([epoch + 1, elapsed, train_loss, lr])
            log_file.flush()

            optimizer.param_groups[0]["lr"] -= 1 / max_epochs

            if np.argmin(val_log[: epoch + 1]) == epoch:
                torch.save(self.model.state_dict(), save_path)

        print(
            f"--- Done. Best iter={np.argmin(val_log) + 1}, loss={np.min(val_log):.4f}"
        )
        if own_file is not None:
            own_file.close()

        self.load(save_path)  # Make sure self.model is the best model

    def train(
        self,
        train_loader,
        val_loader,
        mean,
        std,
        method,
        opt,
        save_path,
        source_path="",
        max_epochs=500,
        verbose=False,
        log_file=None,
        log_prefix=None,
    ):
        """
        Train the model and log losses to CSV.

        Standalone (log_file=None):
          Adam:  epoch, elapsed_sec, epoch_sec, train_loss, val_loss, lr
          LBFGS: iter,  elapsed_sec, train_loss, lr

        Shared log (log_file provided, log_prefix=[fold, phase, source]):
          Columns: fold, phase, source, epoch, elapsed_sec, epoch_sec,
                   train_loss, val_loss, query_loss, support_loss, lr
        """
        self._setup_transfer_learning(method, source_path)

        loss_fn = nn.HuberLoss()

        if opt == "adam":
            self._train_adam(
                train_loader,
                val_loader,
                loss_fn,
                mean,
                std,
                save_path,
                max_epochs,
                verbose,
                log_file=log_file,
                log_prefix=log_prefix,
            )
        elif opt == "lbfgs":
            self._train_lbfgs(
                train_loader,
                loss_fn,
                mean,
                std,
                save_path,
                max_epochs,
                log_file=log_file,
                log_prefix=log_prefix,
            )
        else:
            raise ValueError(f"Unsupported optimizer: {opt}")

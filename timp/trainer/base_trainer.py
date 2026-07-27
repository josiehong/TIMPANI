import csv

import numpy as np
import torch
import torch.nn as nn


class baseTrainer:
    def __init__(self, model, device, config={}):
        self.model = model.float().to(device)
        self.device = device
        self.random_state = config.get("random_state", 42)
        self._set_random_state()
        self.criterion = nn.HuberLoss()

    def _set_random_state(self):
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.random_state)
            torch.cuda.manual_seed_all(self.random_state)

    def _setup_log(
        self,
        save_path,
        csv_header,
        log_file=None,
        log_prefix=None,
        suffix="_training_log.csv",
    ):
        """Set up CSV logging. Returns (log_file, writer, prefix, own_file).

        If log_file is None a new file is opened next to save_path; the caller is
        responsible for closing own_file when done.  If log_file is provided the
        caller owns it and own_file will be None.
        """
        prefix = list(log_prefix) if log_prefix else []
        own_file = None
        if log_file is None:
            log_path = save_path.replace(".pt", suffix)
            own_file = open(log_path, "w", newline="")
            log_file = own_file
            csv.writer(log_file).writerow(csv_header)
            print(f"--- Log: {log_path}")
        return log_file, csv.writer(log_file), prefix, own_file

    def load(self, model_path, encoder_only=False):
        model_state = torch.load(
            model_path, map_location=self.device, weights_only=True
        )
        if encoder_only:
            encoder_state = {
                k: v for k, v in model_state.items() if k.startswith("encoder.")
            }
            self.model.encoder.load_state_dict(encoder_state)
        else:
            self.model.load_state_dict(model_state)

    def load_encoder(self, encoder_path):
        """Load a bare encoder state_dict (e.g. an SMRT warmup or SSL-pretrained
        encoder) into model.encoder. The file must be `model.encoder.state_dict()`,
        matching how warmup and the SSL pretrainer save it."""
        self.model.encoder.load_state_dict(
            torch.load(encoder_path, map_location=self.device, weights_only=True)
        )

    def freeze_encoder(self):
        """Freeze the encoder so training updates the decoder only.

        Used by the deconvolved-representation variant (method v2): a shared,
        pretrained encoder is held fixed while the decoder is adapted/souped per
        source. With an identical frozen encoder across sources, the model soup
        averages only the decoders (encoder averaging is a no-op), so weight-space
        souping is well-behaved.
        """
        n = 0
        for p in self.model.encoder.parameters():
            p.requires_grad = False
            n += p.numel()
        # A frozen backbone is used as a fixed feature extractor: put it in eval
        # mode so dropout/other stochastic layers are off and the encoder is a
        # deterministic function of the molecule. This is what makes its
        # embeddings cacheable across epochs (see TimpTrainer.train).
        self.model.encoder.eval()
        self._encoder_frozen = True
        print(f"--- froze encoder ({n} params, eval mode); training decoder only")

    def inference(self, data_loader, mean, std):
        self.model.eval()
        with torch.no_grad():
            preds = [
                self.model(*[b.to(self.device) for b in batch[:-1]]).cpu().numpy()
                for batch in data_loader
            ]
        return np.vstack(preds) * std + mean

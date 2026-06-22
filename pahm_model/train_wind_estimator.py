# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)

"""Train the wind estimator (Stage 1) with physics parameters frozen.

CON-1: alpha, beta, gamma are frozen. Only the wind estimator and
optional residual network are trained.

Usage:
    uv run python pahm_model/train_wind_estimator.py
    uv run python pahm_model/train_wind_estimator.py --config configs/stage1_config.json
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_config
from dataloader import PAHMDataset, collate_fn
from pahm_estimator import PAHMEstimatorModel
from wind_loss import WindLoss


class FilteredDataset(Dataset):
    """Wraps PAHMDataset and filters by allowed filenames."""

    def __init__(self, full_dataset: PAHMDataset, allowed_files: set[str]):
        self.full_dataset = full_dataset
        self.indices = [
            i for i, fname in enumerate(full_dataset.file_names)
            if fname in allowed_files
        ]
        self.file_names = [full_dataset.file_names[i] for i in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.full_dataset[self.indices[idx]]


def load_splits(splits_path: str) -> tuple[list[str], list[str], list[str]]:
    """Load predefined train/val/test splits from JSON."""
    with open(splits_path) as f:
        data = json.load(f)
    return data["splits"]["train"], data["splits"]["val"], data["splits"]["test"]


class BucketBatchSampler(Sampler):
    """Agrupa secuencias de longitud parecida en cada batch.

    El cuello de botella del entrenamiento es el bucle Python paso a paso del
    rollout autoregresivo: su costo lo fija la secuencia **más larga** del
    batch (las cortas se rellenan con padding hasta esa longitud).  Con
    ``shuffle`` aleatorio, juntar una secuencia de 24k pasos con otras de 4k
    obliga a recorrer 24k pasos para las cuatro → padding desperdiciado.

    Este sampler ordena los índices por longitud y los corta en batches de
    longitud homogénea, de modo que el padding dentro de cada batch es mínimo.
    En cada época baraja el *orden* de los batches (no su contenido) para
    conservar algo de aleatoriedad sin volver a mezclar longitudes dispares.
    """

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        shuffle: bool = True,
        seed: int = 425,
    ) -> None:
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = random.Random(seed)

        order = sorted(range(len(lengths)), key=lambda i: lengths[i])
        self.batches = [
            order[i:i + batch_size] for i in range(0, len(order), batch_size)
        ]

    def __iter__(self):
        batches = list(self.batches)
        if self.shuffle:
            self.rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return len(self.batches)


def build_mask(lengths: torch.Tensor, seq_len: int, device: str) -> torch.Tensor:
    """Construye la máscara de validez para la pérdida con batch_size > 1.

    Los tensores de pérdida cubren los pasos ``1..seq_len-1`` (longitud
    ``T = seq_len - 1``).  Para una secuencia con ``L`` pasos reales, la
    posición ``k`` corresponde al paso original ``k+1`` y es válida solo si
    ``k + 1 <= L - 1``, es decir ``k < L - 1``.  El resto es padding y se
    enmascara con 0.

    Parameters
    ----------
    lengths:
        ``(batch,)`` — número de pasos reales por secuencia (de ``collate_fn``).
    seq_len:
        Longitud (con padding) de las secuencias del batch.
    device:
        Dispositivo destino de la máscara.

    Returns
    -------
    torch.Tensor
        ``(batch, seq_len - 1, 1)`` con 1.0 en pasos reales y 0.0 en padding.
    """
    T = seq_len - 1
    steps = torch.arange(T, device=device).unsqueeze(0)           # (1, T)
    valid = steps < (lengths.to(device).unsqueeze(1) - 1)         # (batch, T)
    return valid.unsqueeze(-1).float()                            # (batch, T, 1)


def make_checkpoint(model, optimizer, scheduler, epoch, best_val_loss,
                    epochs_no_improve, val_loss, cfg, device):
    """Snapshot completo para **reanudar** el entrenamiento (no solo pesos).

    Incluye los estados de modelo, optimizador y scheduler, además de los
    contadores de early-stopping (`best_val_loss`, `epochs_no_improve`), de
    modo que un reinicio continúe exactamente desde esta época en lugar de
    empezar de cero.
    """
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_loss": best_val_loss,
        "epochs_no_improve": epochs_no_improve,
        "val_loss": val_loss,
        "config": {
            "seed": cfg.seed,
            "cell_type": cfg.model.cell_type,
            "hidden_size": cfg.model.hidden_size,
            "num_layers": cfg.model.num_layers,
            "device": device,
            "dt": cfg.ode.dt,
        },
    }


def build_dataloaders(cfg, device: str):
    """Create train/val DataLoaders using predefined splits."""
    full_dataset = PAHMDataset(
        root_dir=cfg.data.data_dir,
        normalize_angles=cfg.data.normalize_angles,
        min_angle=cfg.data.min_angle,
        max_angle=cfg.data.max_angle,
        extension=cfg.data.extension,
    )

    train_files, val_files, _ = load_splits(cfg.data.splits_path)

    train_dataset = FilteredDataset(full_dataset, set(train_files))
    val_dataset = FilteredDataset(full_dataset, set(val_files))

    # Bucketing por longitud: agrupamos secuencias de tamaño parecido en cada
    # batch para minimizar el padding y, con ello, los pasos de bucle
    # desperdiciados en el rollout autoregresivo.
    train_lengths = [
        train_dataset[i][0].shape[0] for i in range(len(train_dataset))
    ]
    train_sampler = BucketBatchSampler(
        train_lengths,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        seed=cfg.seed,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
    )

    print(f"  Train files:   {len(train_dataset)}")
    print(f"  Val files:     {len(val_dataset)}")
    print(f"  Train batches: {len(train_sampler)} (bucketing, batch_size={cfg.data.batch_size})")
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description="Train wind estimator (Stage 1)")
    parser.add_argument("--config", default="configs/stage1_config.json",
                        help="Path to stage1 config JSON")
    parser.add_argument("--checkpoint-dir", default=None,
                        help="Override checkpoint_dir to run a separate experiment "
                             "without touching a previous run (no reset needed)")
    parser.add_argument("--run-name", default=None,
                        help="Optional W&B run name")
    parser.add_argument("--sweep", action="store_true",
                        help="Sweep mode: read hyperparameters from wandb.config, "
                             "never resume, and isolate checkpoints per run")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.checkpoint_dir:
        cfg.checkpoint_dir = args.checkpoint_dir
    device = cfg.model.device

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    # --- W&B ---
    # Envuelto en try/except para no tumbar un entrenamiento headless si W&B
    # no está logueado o falla la red.  resume="allow" reanuda el run previo si
    # existe (consistente con el resume del entrenamiento) y, si no, crea uno
    # nuevo en vez de abortar como haría resume="must".
    use_wandb = _WANDB_AVAILABLE
    if use_wandb:
        try:
            run_id = None
            resume_id_path = os.path.join(cfg.checkpoint_dir, "wandb_run_id.txt")
            # En modo sweep nunca se reanuda: cada run del sweep es independiente.
            if not args.sweep and os.path.exists(resume_id_path):
                with open(resume_id_path) as f:
                    run_id = f.read().strip()
            wandb.init(
                project="pahm-stage1",
                config={
                    "seed": cfg.seed,
                    "cell_type": cfg.model.cell_type,
                    "hidden_size": cfg.model.hidden_size,
                    "num_layers": cfg.model.num_layers,
                    "window_size": cfg.model.window_size,
                    "freeze_physics": cfg.model.freeze_physics,
                    "use_residual": cfg.model.use_residual,
                    "tbptt_window": cfg.model.tbptt_window,
                    "learning_rate": cfg.training.learning_rate,
                    "weight_decay": cfg.training.weight_decay,
                    "num_epochs": cfg.training.num_epochs,
                    "warmup_epochs": cfg.training.warmup_epochs,
                    "lambda_1": cfg.loss.lambda_1,
                    "lambda_2": cfg.loss.lambda_2,
                    "dt": cfg.ode.dt,
                    "device": device,
                },
                name=args.run_name,
                id=run_id,
                resume="allow" if run_id else None,
            )
            if args.sweep:
                # El agente del sweep inyecta los hiperparámetros en wandb.config;
                # los volcamos sobre cfg antes de construir modelo/optimizador.
                wc = wandb.config
                cfg.training.learning_rate = wc.get("learning_rate", cfg.training.learning_rate)
                cfg.training.weight_decay = wc.get("weight_decay", cfg.training.weight_decay)
                cfg.training.num_epochs = wc.get("num_epochs", cfg.training.num_epochs)
                cfg.training.warmup_epochs = wc.get("warmup_epochs", cfg.training.warmup_epochs)
                cfg.model.hidden_size = wc.get("hidden_size", cfg.model.hidden_size)
                cfg.model.cell_type = wc.get("cell_type", cfg.model.cell_type)
                cfg.loss.lambda_1 = wc.get("lambda_1", cfg.loss.lambda_1)
                cfg.loss.lambda_2 = wc.get("lambda_2", cfg.loss.lambda_2)
                # Aísla los checkpoints de cada run del sweep para que no se pisen
                # ni se reanuden entre sí.
                cfg.checkpoint_dir = os.path.join(
                    cfg.checkpoint_dir, "sweeps", wandb.run.id)
                os.makedirs(cfg.checkpoint_dir, exist_ok=True)
            elif run_id is None:
                os.makedirs(cfg.checkpoint_dir, exist_ok=True)
                with open(resume_id_path, "w") as f:
                    f.write(wandb.run.id)
        except Exception as exc:
            print(f"  [W&B] no se pudo inicializar ({exc}); se continúa sin logging.")
            use_wandb = False

    print("=== Stage 1 Wind Estimator Training ===")
    print(f"Config:        {args.config}")
    print(f"Seed:          {cfg.seed}")
    print(f"Device:        {device}")
    print(f"Freeze:        {cfg.model.freeze_physics}")
    print(f"Cell:          {cfg.model.cell_type}")
    print(f"Hidden:        {cfg.model.hidden_size}")
    print(f"Window:        {cfg.model.window_size}")
    print(f"TBPTT window:  {cfg.model.tbptt_window or 'full (sin truncar)'}")
    print(f"LR:            {cfg.training.learning_rate}")
    print(f"Weight decay:  {cfg.training.weight_decay}")
    print(f"Epochs:        {cfg.training.num_epochs}")
    print(f"Warmup:        {cfg.training.warmup_epochs}")
    print(f"Lambda 1/2:    {cfg.loss.lambda_1} / {cfg.loss.lambda_2}")
    print()

    # --- Data ---
    print("Loading data...")
    train_loader, val_loader = build_dataloaders(cfg, device)
    print()

    # --- Model ---
    print("Building model...")
    model = PAHMEstimatorModel(
        dt=cfg.ode.dt,
        hidden_size=cfg.model.hidden_size,
        num_layers=cfg.model.num_layers,
        cell_type=cfg.model.cell_type,
        freeze_physics=cfg.model.freeze_physics,
        use_residual=cfg.model.use_residual,
        tbptt_window=cfg.model.tbptt_window,
        physics_checkpoint=cfg.model.physics_checkpoint,
        device=device,
    )
    model.train()

    param_devices = {p.device for p in model.parameters()}
    print(f"  Params device: {param_devices}")
    assert len(param_devices) == 1, f"Params on multiple devices: {param_devices}"

    # --- Optimizer (only wind_estimator and residual_net) ---
    trainable_params = [
        p for p in model.parameters() if p.requires_grad
    ]
    print(f"  Trainable params: {len(trainable_params)}")
    optimizer = torch.optim.Adam(
        trainable_params,
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: min(1.0, (epoch + 1) / cfg.training.warmup_epochs),
    )

    # --- Loss ---
    loss_fn = WindLoss(
        lambda_1=cfg.loss.lambda_1,
        lambda_2=cfg.loss.lambda_2,
    )

    # --- Supervisión sintética de forma (Idea 1, NFR-6f) ---
    # Enseña la FORMA del viento con un objetivo τ_true conocido, sin tocar las
    # entradas (CON-2) ni la física congelada (CON-1).  Ver synthetic_supervision.py.
    sup_set = None
    if cfg.loss.lambda_sup > 0:
        from synthetic_supervision import SyntheticSupervisionSet, supervised_loss
        phys = model.get_physical_parameters()
        a = next(v for k, v in phys.items() if k.startswith("alpha"))
        b = next(v for k, v in phys.items() if k.startswith("beta"))
        g = next(v for k, v in phys.items() if k.startswith("gamma"))
        print(f"  Supervisión sintética: λ_sup={cfg.loss.lambda_sup}, "
              f"{cfg.loss.n_synthetic} trayectorias, longitudes={cfg.loss.synthetic_seq_lens} "
              f"(física α={a:.1f})")
        sup_set = SyntheticSupervisionSet.build(
            alpha=a, beta=b, gamma=g,
            n_samples=cfg.loss.n_synthetic,
            seq_lens=cfg.loss.synthetic_seq_lens,
            dt=cfg.ode.dt, device=device, seed=cfg.seed + 1,
        )

        # Pre-entrenamiento supervisado puro: lleva al estimador a recuperar la
        # forma del viento ANTES del loop principal (que mezcla recon y aprende
        # lento).  Reproduce el test aislado que sí converge (lr alto, sin recon).
        if cfg.loss.synthetic_pretrain_steps > 0:
            print(f"  Pre-entrenamiento supervisado: "
                  f"{cfg.loss.synthetic_pretrain_steps} pasos, lr={cfg.loss.synthetic_pretrain_lr}")
            pre_opt = torch.optim.Adam(
                model.wind_estimator.parameters(), lr=cfg.loss.synthetic_pretrain_lr)
            pre_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                pre_opt, T_max=cfg.loss.synthetic_pretrain_steps, eta_min=1e-4)
            model.train()
            for it in range(cfg.loss.synthetic_pretrain_steps):
                sf, st = sup_set.sample(16)
                pre_opt.zero_grad()
                l_pre = supervised_loss(model.wind_estimator, sf, st)
                l_pre.backward()
                pre_opt.step()
                pre_sched.step()
                if (it + 1) % 100 == 0:
                    print(f"    pretrain {it + 1:5d}: L_sup={float(l_pre):.4f}")
            os.makedirs(cfg.checkpoint_dir, exist_ok=True)
            torch.save({"model_state_dict": model.state_dict(),
                        "config": {"cell_type": cfg.model.cell_type,
                                   "hidden_size": cfg.model.hidden_size,
                                   "num_layers": cfg.model.num_layers,
                                   "device": device, "dt": cfg.ode.dt}},
                       os.path.join(cfg.checkpoint_dir, "pretrained.pt"))
            print(f"  Checkpoint pre-entrenado guardado: "
                  f"{os.path.join(cfg.checkpoint_dir, 'pretrained.pt')}")

    # --- Reanudación (resume) ---
    # Si existe 'last.pt' se continúa el entrenamiento desde donde quedó:
    # se restauran pesos, optimizador, scheduler y los contadores de
    # early-stopping.  Así un corte no obliga a re-entrenar desde cero.
    best_val_loss = float("inf")
    epochs_no_improve = 0
    start_epoch = 0
    patience = cfg.training.patience

    last_ckpt_path = os.path.join(cfg.checkpoint_dir, "last.pt")
    if os.path.exists(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        best_val_loss = ckpt["best_val_loss"]
        epochs_no_improve = ckpt["epochs_no_improve"]
        start_epoch = ckpt["epoch"] + 1
        print(f"Resuming from '{last_ckpt_path}' at epoch {start_epoch} "
              f"(best_val_loss={best_val_loss:.6f})")

    print(f"\n{'Epoch':>6}  {'Train Loss':>12}  {'Val Loss':>12}  "
          f"{'L_recon':>10}  {'L_pars':>10}  {'L_smth':>10}  {'L_sup':>10}  "
          f"{'LR':>10}  {'GradNorm':>8}  {'Time':>8}")
    print("-" * 110)

    for epoch in range(start_epoch, cfg.training.num_epochs):
        epoch_start = time.time()

        # --- Train ---
        model.train()
        train_losses = []
        grad_norms = []
        sup_losses = []

        for batch in train_loader:
            pwm_padded, lengths, angle_padded = batch
            seq_len = pwm_padded.shape[1]

            u = pwm_padded.to(device)
            theta_true = angle_padded.to(device)
            t = torch.linspace(0, (seq_len - 1) * cfg.ode.dt, seq_len, device=device)

            optimizer.zero_grad()

            theta_pred = model(t, u)  # (batch, seq_len, 2)

            # Máscara de validez para soportar batch_size > 1.  Los tensores
            # de pérdida cubren los pasos 1..seq_len-1; la posición k (paso
            # original k+1) es real solo si k < length-1.  Así el padding de
            # las secuencias cortas no contamina la pérdida.
            mask = build_mask(lengths, seq_len, device)

            # Pérdida regularizada: pasamos tau_w real para que los términos
            # de parsimonia λ₁·||τ̂_w||² y suavizado λ₂·||Δτ̂_w||² se
            # calculen.  Si tau_w=None, la regularización se desactiva
            # y solo se optimiza MSE (reconstrucción), que no fuerza al
            # estimador a ser pequeño ni suave.
            loss_total, components = loss_fn(
                theta_obs=theta_true[:, 1:, :],
                theta_hat=theta_pred[:, 1:, :1],
                tau_w=model.last_tau_w,
                mask=mask,
            )

            # Supervisión sintética de forma (Idea 1): enseña τ̂ -> τ_true en
            # modo filtro sobre estado observado.  Entrada = 4 canales (CON-2 ✓).
            if sup_set is not None:
                sf, st = sup_set.sample(cfg.data.batch_size)
                l_sup = supervised_loss(model.wind_estimator, sf, st)
                loss_total = loss_total + cfg.loss.lambda_sup * l_sup
                sup_losses.append(l_sup.item())

            loss_total.backward()

            # Gradient clipping: previene explosión de gradiente en secuencias
            # largas (Altos_*.csv tiene ~24k pasos con BPTT completo).
            # max_norm=1.0 es un valor conservador estándar para RNNs.
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_params, max_norm=cfg.training.grad_clip_max_norm
            )

            optimizer.step()

            train_losses.append(loss_total.item())
            grad_norms.append(grad_norm.item())

        # --- Validation ---
        model.eval()
        val_losses = []
        val_components = {"l_recon": [], "l_parsimony": [], "l_smooth": []}

        with torch.no_grad():
            for batch in val_loader:
                pwm_padded, lengths, angle_padded = batch
                seq_len = pwm_padded.shape[1]

                u = pwm_padded.to(device)
                theta_true = angle_padded.to(device)
                t = torch.linspace(0, (seq_len - 1) * cfg.ode.dt, seq_len, device=device)

                theta_pred = model(t, u)

                # Misma pérdida regularizada (y misma máscara) que en training
                mask = build_mask(lengths, seq_len, device)
                loss_total, components = loss_fn(
                    theta_obs=theta_true[:, 1:, :],
                    theta_hat=theta_pred[:, 1:, :1],
                    tau_w=model.last_tau_w,
                    mask=mask,
                )

                val_losses.append(loss_total.item())
                for key in val_components:
                    val_components[key].append(components[key].item())

        # --- Metrics ---
        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        avg_l_recon = np.mean(val_components["l_recon"])
        avg_l_pars = np.mean(val_components["l_parsimony"])
        avg_l_smth = np.mean(val_components["l_smooth"])
        avg_grad_norm = np.mean(grad_norms)
        avg_l_sup = np.mean(sup_losses) if sup_losses else 0.0
        current_lr = scheduler.get_last_lr()[0]
        elapsed = time.time() - epoch_start

        print(f"{epoch:>6}  {avg_train_loss:>12.6f}  {avg_val_loss:>12.6f}  "
              f"{avg_l_recon:>10.6f}  {avg_l_pars:>10.6f}  {avg_l_smth:>10.6f}  "
              f"{avg_l_sup:>10.6f}  "
              f"{current_lr:>10.2e}  {avg_grad_norm:>8.3f}  {elapsed:>7.1f}s")

        # --- W&B logging ---
        if use_wandb and wandb.run is not None:
            wandb.log(
                {
                    "epoch": epoch,
                    "train/loss": avg_train_loss,
                    "train/grad_norm": avg_grad_norm,
                    "val/loss": avg_val_loss,
                    "val/l_recon": avg_l_recon,
                    "val/l_parsimony": avg_l_pars,
                    "val/l_smooth": avg_l_smth,
                    "train/lr": current_lr,
                },
                step=epoch,
            )

        # --- LR scheduler ---
        scheduler.step()

        # --- Early stopping ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            is_best = True
        else:
            epochs_no_improve += 1
            is_best = False

        # --- Checkpoints ---
        # 'last.pt' (estado completo) se sobreescribe cada época: es el punto de
        # reanudación.  'best_model.pt' guarda el mejor por val_loss y, cada 10
        # épocas, un checkpoint periódico.
        os.makedirs(cfg.checkpoint_dir, exist_ok=True)
        ckpt = make_checkpoint(
            model, optimizer, scheduler, epoch,
            best_val_loss=best_val_loss,
            epochs_no_improve=epochs_no_improve,
            val_loss=avg_val_loss, cfg=cfg, device=device,
        )
        torch.save(ckpt, last_ckpt_path)
        if is_best:
            torch.save(ckpt, os.path.join(cfg.checkpoint_dir, "best_model.pt"))
        if (epoch + 1) % 10 == 0:
            torch.save(ckpt, os.path.join(
                cfg.checkpoint_dir, f"checkpoint_epoch_{epoch:04d}.pt"))

        if epochs_no_improve >= patience:
            print(f"\nEarly stopping after {epoch + 1} epochs (no improvement for {patience})")
            break

    # --- Final summary ---
    print("\n=== Training complete ===")
    print(f"Best val loss: {best_val_loss:.6f}")
    print(f"Checkpoint:    {os.path.join(cfg.checkpoint_dir, 'best_model.pt')}")
    print(f"Device used:   {device}")

    if use_wandb and wandb.run is not None:
        wandb.finish()


if __name__ == "__main__":
    main()

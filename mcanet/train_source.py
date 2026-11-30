"""Source-supervised training example for binary segmentation."""


def train_source_epoch(model, loader, optimizer, loss_fn, device):
    """Run one supervised epoch with a caller-provided model and loss."""
    model.train()
    total_loss = 0.0
    batches = 0

    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        output = model(images)
        if isinstance(output, dict):
            output = output["main"]
        elif isinstance(output, (tuple, list)):
            output = output[-1]

        loss = loss_fn(output, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.detach().item()
        batches += 1

    if batches == 0:
        raise ValueError("The source loader is empty")
    return total_loss / batches


def train_source_stage(model, loader, optimizer, loss_fn, device, epochs,
                       checkpoint_dir, previous_stage_dir=None):
    """Initialize from a preceding stage and save the final model state."""
    from pathlib import Path
    import torch

    if epochs < 1:
        raise ValueError("epochs must be positive")

    if previous_stage_dir is not None:
        previous_path = Path(previous_stage_dir) / "LATEST.pth"
        state = torch.load(previous_path, map_location=device, weights_only=True)
        model.load_state_dict(state)

    for _ in range(epochs):
        final_loss = train_source_epoch(model, loader, optimizer, loss_fn, device)

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    latest_path = checkpoint_dir / "LATEST.pth"
    torch.save(model.state_dict(), latest_path)
    return final_loss, latest_path

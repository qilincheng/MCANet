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

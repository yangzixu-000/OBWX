import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support


def create_optimizer(model, config):
    opt_type = config.get('type', 'AdamW').lower()

    if opt_type == 'sgd':
        return optim.SGD(
            model.parameters(),
            lr=config.get('lr', 0.01),
            momentum=config.get('momentum', 0.9),
            weight_decay=config.get('weight_decay', 1e-4)
        )
    else:
        return optim.AdamW(
            model.parameters(),
            lr=config.get('lr', 1e-4),
            weight_decay=config.get('weight_decay', 1e-5),
            betas=config.get('betas', (0.9, 0.999))
        )


def create_scheduler(optimizer, config, steps_per_epoch=None):
    if config is None:
        return None

    sched_type = config.get('type', 'cosine').lower()
    per_batch = config.get('per_batch', False)

    if sched_type == 'steplr':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.get('step_size', 20),
            gamma=config.get('gamma', 0.5)
        )
    elif sched_type == 'cosine':
        T_max = config.get('T_max', 80)
        if per_batch and steps_per_epoch:
            T_max = T_max * steps_per_epoch
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=T_max,
            eta_min=config.get('eta_min', 1e-7)
        )
    else:
        T_0 = config.get('T_0', 10)
        if per_batch and steps_per_epoch:
            T_0 = T_0 * steps_per_epoch
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=T_0,
            T_mult=config.get('T_mult', 2),
            eta_min=config.get('eta_min', 1e-6)
        )

    scheduler.per_batch = per_batch
    return scheduler


def train_model(model, model_name, train_loader, val_loader, test_loader,
                config, optimizer_config, scheduler_config=None):
    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{model_name}: {total_params:,} params, {trainable_params:,} trainable")

    optimizer = create_optimizer(model, optimizer_config)

    steps_per_epoch = len(train_loader)
    scheduler = create_scheduler(optimizer, scheduler_config, steps_per_epoch)

    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler('cuda')

    epochs = config['training']['epochs']
    model_save_path = config['output']['model_save_path']

    is_densenet = (model_name == "DenseNet121")

    best_val_acc = 0.0
    train_losses, train_accs, val_accs = [], [], []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f'{model_name} Epoch {epoch + 1}/{epochs}')

        for batch_idx, (inputs, labels) in enumerate(pbar):
            valid_mask = labels != -1
            inputs = inputs[valid_mask].to(device, non_blocking=True)
            labels = labels[valid_mask].to(device, non_blocking=True)

            if inputs.size(0) == 0:
                continue

            optimizer.zero_grad()

            with autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if is_densenet and scheduler:
                scheduler.step()

            train_loss += loss.item()
            _, preds = outputs.max(1)
            train_total += labels.size(0)
            train_correct += preds.eq(labels).sum().item()

            if batch_idx % 20 == 0:
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100. * preds.eq(labels).sum().item() / labels.size(0):.2f}%'
                })

        if not is_densenet and scheduler:
            scheduler.step()

        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                valid_mask = labels != -1
                inputs = inputs[valid_mask].to(device)
                labels = labels[valid_mask].to(device)

                if inputs.size(0) == 0:
                    continue

                outputs = model(inputs)
                _, preds = outputs.max(1)
                val_total += labels.size(0)
                val_correct += preds.eq(labels).sum().item()

        train_acc = 100 * train_correct / train_total if train_total > 0 else 0
        val_acc = 100 * val_correct / val_total if val_total > 0 else 0
        current_lr = optimizer.param_groups[0]['lr']

        print(f'Epoch {epoch + 1}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%, LR: {current_lr:.2e}')

        train_losses.append(train_loss / len(train_loader))
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        if val_acc > best_val_acc + 0.1:
            best_val_acc = val_acc
            model_filename = f"best_{model_name.lower().replace('-', '_')}.pth"
            torch.save(model.state_dict(), os.path.join(model_save_path, model_filename))
            print(f"  -> Saved best model")

    model_path = os.path.join(model_save_path, f"best_{model_name.lower().replace('-', '_')}.pth")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))

    model.eval()
    test_correct = 0
    test_total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            valid_mask = labels != -1
            inputs = inputs[valid_mask].to(device)
            labels = labels[valid_mask].to(device)

            outputs = model(inputs)
            _, preds = outputs.max(1)
            test_total += labels.size(0)
            test_correct += preds.eq(labels).sum().item()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_acc = 100 * test_correct / test_total if test_total > 0 else 0
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted', zero_division=0
    )

    print(f"Test Acc: {test_acc:.2f}%, Best Val Acc: {best_val_acc:.2f}%, F1: {f1:.4f}")

    return {
        'model_name': model_name,
        'test_accuracy': test_acc,
        'best_val_accuracy': best_val_acc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'train_losses': train_losses,
        'train_accuracies': train_accs,
        'val_accuracies': val_accs
    }
"""
Neural Network Visualizer — MNIST Digit Recognition
====================================================
Controls:
  T  — start / pause training
  C  — clear screen stats
  Q / ESC — quit

Files needed in same folder:
  main.py
  Objects.py
  mnist_mapped.csv

Install requirements:
  pip install pygame torch torchvision scikit-learn pandas numpy
"""

import sys
import numpy as np
import pandas as pd
import pygame
from pygame.locals import *
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim

from Objects import Box, Neuron, Connection

# ─────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────
print("Loading mnist_mapped.csv …")
data = pd.read_csv("mnist_test.csv")

# Auto-detect label column
print("Columns:", data.columns[:5].tolist())
label_col = None
for col in data.columns:
    if "label" in col.lower() or col == "0":
        label_col = col
        break
if label_col is None:
    label_col = data.columns[0]   # assume first column is label
print(f"Using '{label_col}' as label column")

labels   = data[label_col].values
features = data.drop(columns=[label_col]).values.astype(np.float32) / 255.0
X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2, random_state=42, stratify=labels
)

X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_t  = torch.tensor(X_test,  dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
y_test_t  = torch.tensor(y_test,  dtype=torch.long)

train_dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
train_loader  = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)

print(f"  Train: {len(X_train)}   Test: {len(X_test)}")

# ─────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────
class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)          # raw logits

model     = MNISTNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def softmax_np(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

# ─────────────────────────────────────────────────────────────────
# PYGAME SETUP
# ─────────────────────────────────────────────────────────────────
pygame.init()

WIDTH, HEIGHT = 1280, 800
win   = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Neural Network Visualizer")
clock = pygame.font.SysFont("consolas", 20)
small = pygame.font.SysFont("consolas", 14)
clk   = pygame.time.Clock()

BG    = (10, 12, 22)
WHITE = (230, 235, 255)
GREY  = (100, 110, 140)
GREEN = (50, 210, 80)
RED   = (220, 55, 55)
CYAN  = (50, 200, 220)
GOLD  = (255, 200, 50)

DIGIT_COLORS = [
    (255, 80, 80), (80, 180, 255), (80, 220, 100), (255, 200, 50),
    (190, 80, 255), (255, 130, 50), (50, 210, 200), (210, 210, 80),
    (150, 100, 255), (255, 80, 160),
]

# ─────────────────────────────────────────────────────────────────
# LAYOUT — pixel grid (left quarter of screen)
# ─────────────────────────────────────────────────────────────────
INPUT_SIZE   = 28
GRID_W       = WIDTH // 4 - 10          # ~305 px
CELL         = GRID_W / INPUT_SIZE      # size of one pixel cell
GRID_X       = 8
GRID_Y       = HEIGHT // 2 - (GRID_W // 2)   # vertically centred

box_list = []
for row in range(INPUT_SIZE):
    for col in range(INPUT_SIZE):
        x = GRID_X + col * CELL
        y = GRID_Y + row * CELL
        box_list.append(Box((x, y), CELL))

# ─────────────────────────────────────────────────────────────────
# LAYOUT — neural network diagram (right 3/4 of screen)
# ─────────────────────────────────────────────────────────────────
NET_X_START  = WIDTH // 4 + 10          # where the network starts
NET_X_END    = WIDTH - 120
NET_Y_TOP    = 40
NET_Y_BOT    = HEIGHT - 40

# Number of neurons we SHOW per layer (not all 128/64 — too many lines)
SHOW         = [20, 32, 20, 10]         # input sample, h1, h2, output
LAYER_NAMES  = ["Input\n(784)", "Hidden 1\n(128)", "Hidden 2\n(64)", "Output\n(10)"]

layer_xs = [
    NET_X_START + i * (NET_X_END - NET_X_START) // (len(SHOW) - 1)
    for i in range(len(SHOW))
]

def make_ys(n):
    if n == 1: return [(NET_Y_TOP + NET_Y_BOT) // 2]
    return [int(NET_Y_TOP + i * (NET_Y_BOT - NET_Y_TOP) / (n - 1)) for i in range(n)]

neural      = []   # list of lists of Neuron
connections = []   # list of lists of Connection

for li, (n, lx) in enumerate(zip(SHOW, layer_xs)):
    ys  = make_ys(n)
    layer = [Neuron(lx, y) for y in ys]
    neural.append(layer)

for li in range(1, len(neural)):
    layer_conns = [Connection(a, b) for a in neural[li-1] for b in neural[li]]
    connections.append(layer_conns)

# Index maps: which real neuron indices do our visible neurons correspond to?
# Input: evenly spaced from 784
inp_idx = np.linspace(0, 783, SHOW[0], dtype=int)
# H1: evenly spaced from 128
h1_idx  = np.linspace(0, 127, SHOW[1], dtype=int)
# H2: evenly spaced from 64
h2_idx  = np.linspace(0,  63, SHOW[2], dtype=int)

# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────
def update_connection_weights():
    """Read current model weights and assign sampled values to visual connections."""
    W1 = model.fc1.weight.detach().cpu().numpy()  # (128, 784)
    W2 = model.fc2.weight.detach().cpu().numpy()  # (64,  128)
    W3 = model.fc3.weight.detach().cpu().numpy()  # (10,   64)

    # inp → h1 connections
    for ci, conn in enumerate(connections[0]):
        ai = ci // SHOW[1]    # which input neuron (shown index)
        bi = ci  % SHOW[1]    # which h1 neuron (shown index)
        real_inp = inp_idx[ai]
        real_h1  = h1_idx[bi]
        conn.val = float(W1[real_h1, real_inp])

    # h1 → h2 connections
    for ci, conn in enumerate(connections[1]):
        ai = ci // SHOW[2]
        bi = ci  % SHOW[2]
        real_h1 = h1_idx[ai]
        real_h2 = h2_idx[bi]
        conn.val = float(W2[real_h2, real_h1])

    # h2 → output connections
    for ci, conn in enumerate(connections[2]):
        ai = ci // SHOW[3]
        bi = ci  % SHOW[3]
        real_h2 = h2_idx[ai]
        conn.val = float(W3[bi, real_h2])


def update_neuron_activations(sample_x, output_logits):
    """Set neuron brightness based on activations from a forward pass."""
    with torch.no_grad():
        x_t  = torch.tensor(sample_x, dtype=torch.float32).unsqueeze(0)
        a1   = torch.relu(model.fc1(x_t)).squeeze().numpy()   # (128,)
        a2   = torch.relu(model.fc2(
                    torch.relu(model.fc1(x_t)))).squeeze().numpy()   # (64,)

    # normalise 0-1 for colour
    def norm(v): mx = v.max(); return v/mx if mx>0 else v

    a1n = norm(a1); a2n = norm(a2)

    # Input layer — raw pixel values
    for i, n in enumerate(neural[0]):
        n.activation = float(sample_x[inp_idx[i]])

    # H1
    for i, n in enumerate(neural[1]):
        n.activation = float(a1n[h1_idx[i]])

    # H2
    for i, n in enumerate(neural[2]):
        n.activation = float(a2n[h2_idx[i]])

    # Output — softmax probabilities
    probs = softmax_np(output_logits)
    for i, n in enumerate(neural[3]):
        n.activation = float(probs[i])

    return probs


def draw_text(surface, text, x, y, fnt, color=WHITE):
    s = fnt.render(text, True, color)
    surface.blit(s, (x, y))


def draw_panel(surface, x, y, w, h, col=(18,22,38), border=(40,50,80)):
    pygame.draw.rect(surface, col,    (x,y,w,h), border_radius=8)
    pygame.draw.rect(surface, border, (x,y,w,h), 1, border_radius=8)


# ─────────────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────────────
mode           = "stopped"
batch_iterator = iter(train_loader)
output_logits  = None
target_label   = None
batch_count    = 0
correct        = 0
sample_x       = np.zeros(784)    # current sample pixels
probs          = np.ones(10) * 0.1
predicted      = -1
epoch_count    = 0
running        = True

update_connection_weights()       # initialise with random weights

while running:
    clk.tick(30)
    win.fill(BG)

    # ── TRAINING STEP ───────────────────────────────────────────
    if mode == "train":
        try:
            batch_data, batch_labels = next(batch_iterator)
        except StopIteration:
            batch_iterator = iter(train_loader)
            epoch_count   += 1
            batch_data, batch_labels = next(batch_iterator)

        # Use first sample in batch for display
        sample_x = batch_data[0].numpy()                # (784,)
        for b, box in enumerate(box_list):
            box.val = float(sample_x[b])

        # Forward + backward
        optimizer.zero_grad()
        output     = model(batch_data)
        loss       = criterion(output, batch_labels)
        loss.backward()
        optimizer.step()

        output_logits = output[0].detach().cpu().numpy()   # first sample
        target_label  = int(batch_labels[0].item())

        update_connection_weights()
        probs     = update_neuron_activations(sample_x, output_logits)
        predicted = int(np.argmax(probs))

        batch_count += 1
        if predicted == target_label:
            correct += 1

    # ── DRAW CONNECTIONS ────────────────────────────────────────
    for layer_conns in connections:
        for conn in layer_conns:
            conn.draw(win)

    # ── DRAW NEURONS ────────────────────────────────────────────
    for li, layer in enumerate(neural):
        for ni, neuron in enumerate(layer):
            if li == len(neural) - 1:        # output layer
                is_best = (ni == predicted and predicted >= 0)
                col = DIGIT_COLORS[ni] if is_best else (40, 40, 60)
                neuron.draw(win, color=col, radius=14)
                # probability label
                p_txt = small.render(f"{probs[ni]*100:.1f}%", True,
                                     DIGIT_COLORS[ni] if is_best else GREY)
                win.blit(p_txt, (neuron.x + 18, neuron.y - 8))
                # digit label
                d_txt = clock.render(str(ni), True, DIGIT_COLORS[ni])
                win.blit(d_txt, (neuron.x - 8, neuron.y - 10))
            else:
                neuron.draw(win)

    # ── DRAW PIXEL GRID ─────────────────────────────────────────
    for box in box_list:
        box.draw(win)
    # Grid border
    pygame.draw.rect(win, CYAN,
                     (GRID_X-1, GRID_Y-1, GRID_W+2, GRID_W+2), 2)

    # ── LAYER LABELS ────────────────────────────────────────────
    for li, (lx, name) in enumerate(zip(layer_xs, LAYER_NAMES)):
        for row, line in enumerate(name.split("\n")):
            t = small.render(line, True, GREY)
            win.blit(t, (lx - t.get_width()//2, HEIGHT - 36 + row*15))

    # ── HUD (top-left) ──────────────────────────────────────────
    hud_y = 10
    mode_col = GREEN if mode == "train" else RED
    draw_text(win, f"[T] {'TRAINING' if mode=='train' else 'PAUSED'}",
              GRID_X, hud_y, clock, mode_col); hud_y += 28

    if target_label is not None:
        draw_text(win, f"Target : {target_label}", GRID_X, hud_y, clock, WHITE); hud_y += 26
        draw_text(win, f"Predict: {predicted}",    GRID_X, hud_y, clock,
                  GREEN if predicted == target_label else RED); hud_y += 26
        acc = (correct / batch_count * 100) if batch_count > 0 else 0
        draw_text(win, f"Accuracy: {acc:.1f}%  ({correct}/{batch_count})",
                  GRID_X, hud_y, clock, GOLD); hud_y += 26
        draw_text(win, f"Batches: {batch_count}  Epoch: {epoch_count}",
                  GRID_X, hud_y, small, GREY); hud_y += 22

    # ── RESULT BOX (top-right) ──────────────────────────────────
    if predicted >= 0:
        rx = WIDTH - 115
        draw_panel(win, rx-10, 10, 120, 80)
        draw_text(win, "Prediction", rx, 14, small, GREY)
        big = pygame.font.SysFont("consolas", 52, bold=True)
        bt  = big.render(str(predicted), True, DIGIT_COLORS[predicted])
        win.blit(bt, (rx + 30, 28))

    pygame.display.flip()

    # ── EVENTS ──────────────────────────────────────────────────
    for event in pygame.event.get():
        if event.type == QUIT:
            running = False
        if event.type == KEYDOWN:
            if event.key in (K_ESCAPE, K_q):
                running = False
            if event.key == K_t:
                mode = "stopped" if mode == "train" else "train"
            if event.key == K_c:
                batch_count = 0; correct = 0

pygame.quit()
sys.exit()

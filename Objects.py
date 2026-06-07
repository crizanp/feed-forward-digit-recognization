import pygame
import numpy as np

pygame.font.init()
font = pygame.font.SysFont("arial", 18)


class Box:
    """One pixel cell in the 28x28 drawing grid."""
    def __init__(self, pos, BOX_LENGTH):
        self.pos = pos
        self.rect = pygame.Rect(int(pos[0]), int(pos[1]), int(BOX_LENGTH), int(BOX_LENGTH))
        self.val = 0  # 0.0 – 1.0

    def draw(self, surface):
        v = int(max(0, min(1, self.val)) * 255)
        pygame.draw.rect(surface, (v, v, v), self.rect)   # white digit on black
        # faint grid line
        pygame.draw.rect(surface, (30, 30, 30), self.rect, 1)


class Neuron:
    """A single neuron circle drawn on screen."""
    def __init__(self, x, y):
        self.x = int(x)
        self.y = int(y)
        self.activation = 0.0   # 0-1, set externally

    def draw(self, surface, color=None, radius=7):
        if color is None:
            # brightness by activation
            v = int(max(0, min(1, self.activation)) * 220)
            color = (0, v, v)            # cyan glow
        pygame.draw.circle(surface, color, (self.x, self.y), radius)
        pygame.draw.circle(surface, (80, 80, 80), (self.x, self.y), radius, 1)


class Connection:
    """
    A weighted connection between two neurons.
    self.val  — raw weight (can be any float)
    Positive weights → blue, negative → red, brightness by magnitude.
    """
    def __init__(self, first, second):
        self.first  = first
        self.second = second
        self.val    = 0.0   # raw weight

    def draw(self, surface, alpha_surface=None):
        # Normalise weight to a colour
        w = self.val
        mag = min(abs(w) * 80, 200)          # brightness 0-200
        mag = int(mag)
        if w >= 0:
            color = (0, 0, mag)              # blue = positive weight
        else:
            color = (mag, 0, 0)             # red  = negative weight

        if mag < 15:                         # skip near-zero (cleaner look)
            return

        pygame.draw.line(surface, color,
                         (self.first.x,  self.first.y),
                         (self.second.x, self.second.y), 1)

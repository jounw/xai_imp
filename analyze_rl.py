"""Load a trained Actor checkpoint."""
import torch

from rppo import Actor

torch.set_num_threads(1)


def load(path, memory=True):
    """Load a trained Actor checkpoint in eval mode."""
    actor = Actor(32, memory)
    actor.load_state_dict(torch.load(path))
    actor.eval()
    return actor

import math
import numpy as np

def softmax(scores: list[float]) -> list[float]:
    
    scores = np.array(scores)
    maximum = scores.max()

    exponentials = np.exp((scores - maximum))
    denom = exponentials.sum()

    return (exponentials / denom).tolist()

import torch
import torch.nn as nn

def train_neuron(features: torch.Tensor, labels: torch.Tensor, initial_weights: torch.Tensor, initial_bias: float, learning_rate: float, epochs: int) -> tuple[list[float], float, list[float]]:
    """
    Simulates a single neuron with sigmoid activation and trains it using
    backpropagation with MSE loss via SGD.

    Args:
        features: Input feature tensor of shape (n_samples, n_features)
        labels: Binary label tensor of shape (n_samples,)
        initial_weights: Initial weight tensor of shape (n_features,)
        initial_bias: Initial bias scalar
        learning_rate: Learning rate for SGD
        epochs: Number of training epochs

    Returns:
        Tuple of (updated_weights, updated_bias, mse_values) all rounded to 4 decimal places
    """

    weights = initial_weights.clone().detach().requires_grad_(True)
    bias = torch.tensor(initial_bias, requires_grad = True)
    sigmoid = nn.Sigmoid()
    msevals = []
    mseloss = nn.MSELoss()

    for epoch in range(epochs):
        weights.grad = None
        bias.grad = None

        logits = features @ weights + bias
        preds = sigmoid(logits)

        loss = mseloss(preds, labels)
        loss.backward()

        msevals.append(loss.detach().float().round(decimals=4).item())

        with torch.no_grad():
            weights -= learning_rate * weights.grad
            bias -= learning_rate * bias.grad

    return tuple([
        weights.detach().round(decimals=4).tolist(),
        bias.detach().round(decimals=4).tolist(), 
        msevals])



            
   
   
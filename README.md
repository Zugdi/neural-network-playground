# Neural Network Playground 2.0 🧠

An interactive neural-network learning lab built from scratch with pure Python and Tkinter.

![Neural Network Playground Screenshot](screenshot.PNG)

## Features

- **Four datasets:** XOR, AND, OR and NAND
- **Live training:** Train, pause, resume, or train one epoch at a time
- **Adjustable architecture:** 2–8 hidden neurons
- **Learning-rate control:** Adjust the learning rate while training
- **Training speed:** Choose how many epochs run per update
- **Network visualization:** See neurons and weighted connections
- **Decision map:** Watch the model's output across the 2D input space
- **Loss chart:** Track training loss over time
- **Prediction table:** Compare target values and model predictions
- **Pure Python:** No external packages, API keys, or GPU required

## Requirements

- Python 3.8+
- Tkinter
- PyCharm Community Edition or another Python IDE

Tkinter is included with most standard Python installations.

## Run in PyCharm

1. Download and extract this repository.
2. Open the project folder in PyCharm.
3. Open `main.py`.
4. Right-click inside the editor and select **Run 'main'**.
5. Choose a dataset and press **Train**.

## How to experiment

1. Select XOR, AND, OR, or NAND.
2. Change the number of hidden neurons.
3. Adjust the learning rate.
4. Press **Reset** after changing the network size to create a fresh network.
5. Press **Train**, **Pause**, or **Train 1 Epoch**.
6. Observe the loss curve, decision map, and prediction table.

## Network

- 2 input neurons
- One hidden layer with 2–8 neurons
- 1 sigmoid output neuron
- `tanh` hidden activation
- Backpropagation
- Stochastic gradient descent

## License

MIT

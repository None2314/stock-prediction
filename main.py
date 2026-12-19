import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np

# data 
ticker = yf.Ticker("NVDA")
data = ticker.history(
    period="10y",
    interval="1d",
    auto_adjust=True
)
print(data.head())
print(data.info())

#graph 
plt.figure(figsize=(12, 6))
plt.plot(data.index, data["Close"])
plt.title("NVIDIA Stock Price (2016-2026)")
plt.xlabel("Date")
plt.ylabel("Adjusted Price (USD)")
plt.grid(True)
plt.show()

#functions 
def normalize(train):
    out=[]
    min_val = train.min()
    max_val = train.max()
    for input in train:
        out.append((input - min_val) / (max_val - min_val) if max_val != min_val else 0)
    return out

#main
prices = data["Close"].values
n = len(prices)
train_size = int(0.7 * n)
val_size = int(0.15 * n)
train = prices[:train_size]
validation = prices[train_size:train_size + val_size]
test = prices[train_size + val_size:]
train_norm = normalize(train)
min_val = train.min()
max_val = train.max()
validation_norm = (validation - min_val) / (max_val - min_val)
test_norm = (test - min_val) / (max_val - min_val)

x_train=[]
y_train=[]
for i in range(len(train_norm)-30):
    x_train.append(train_norm[i:i+30])
    y_train.append(train_norm[i+30])

validation_data = np.concatenate((train_norm[-30:], validation_norm))
x_val=[]
y_val=[]
for i in range(len(validation_data)-30):
    x_val.append(validation_data[i:i+30])
    y_val.append(validation_data[i+30])

test_data = np.concatenate((validation_norm[-30:], test_norm))
x_test=[]
y_test=[]
for i in range(len(test_data)-30):
    x_test.append(test_data[i:i+30])
    y_test.append(test_data[i+30])

x_train = np.array(x_train)
y_train = np.array(y_train)

x_val = np.array(x_val)
y_val = np.array(y_val)

x_test = np.array(x_test)
y_test = np.array(y_test)





from src.neuron import Neuron
from src.layer import Layer
import numpy as np




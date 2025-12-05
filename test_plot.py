import matplotlib.pyplot as plt
import random
import time

x_data = []
y_data = []

plt.ion()  # 対話モードON
fig, ax = plt.subplots()
line, = ax.plot([], [], '-o')
ax.set_xlim(0, 100)
ax.set_ylim(0, 10)

for i in range(100):
    x_data.append(i)
    y_data.append(random.uniform(0, 10))

    line.set_data(x_data, y_data)
    plt.draw()
    plt.pause(0.01)  # 10ms 更新

plt.ioff()
plt.show()

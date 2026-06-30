import numpy as np
import matplotlib.pyplot as plt

a = np.arange(1, 10)
fig = plt.figure()
ax = fig.add_subplot(111)
ax.text(5, 5, "aaa")
plt.plot(a)
plt.show()

import matplotlib.axes as ax
import matplotlib.pyplot as plt


try:
    plt.style.use('seaborn-v0_8')   # matplotlib >= 3.6 renamed the old 'seaborn' style
except OSError:
    plt.style.use('seaborn')        # older matplotlib
plt.rcParams['image.cmap'] = 'winter_r'
plt.rcParams['font.family'] = 'serif'


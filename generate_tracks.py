import numpy as np
import os

os.makedirs('tracks', exist_ok=True)

# 1. Oval
straight_length = 300.0
radius = 80.0
width = 12.0
n_points = 200

n_straight = 50
n_curve = 50

# Bottom straight
x1 = np.linspace(0, straight_length, n_straight, endpoint=False)
y1 = np.zeros_like(x1)

# Right semicircle
theta1 = np.linspace(-np.pi/2, np.pi/2, n_curve, endpoint=False)
x2 = straight_length + radius * np.cos(theta1)
y2 = radius + radius * np.sin(theta1)

# Top straight
x3 = np.linspace(straight_length, 0, n_straight, endpoint=False)
y3 = np.full_like(x3, 2 * radius)

# Left semicircle
theta2 = np.linspace(np.pi/2, 3*np.pi/2, n_curve, endpoint=False)
x4 = radius * np.cos(theta2)
y4 = radius + radius * np.sin(theta2)

x = np.concatenate([x1, x2, x3, x4])
y = np.concatenate([y1, y2, y3, y4])
w = np.full_like(x, width)

with open('tracks/oval.csv', 'w') as f:
    f.write('x,y,width\n')
    for xi, yi, wi in zip(x, y, w):
        f.write(f'{xi:.2f},{yi:.2f},{wi:.2f}\n')

# 2. Silverstone simple (flowing, sweeps, straight, hairpin)
t = np.linspace(0, 2*np.pi, 200, endpoint=False)
x_silver = 1000 * np.sin(t) + 300 * np.sin(3*t) - 200 * np.cos(2*t)
y_silver = 800 * np.cos(t) + 400 * np.sin(2*t)
w_silver = 12 + 3 * np.sin(t)**2

with open('tracks/silverstone_simple.csv', 'w') as f:
    f.write('x,y,width\n')
    for xi, yi, wi in zip(x_silver, y_silver, w_silver):
        f.write(f'{xi:.2f},{yi:.2f},{wi:.2f}\n')

# 3. Monza simple (long straights, chicanes, sweeping finish)
t = np.linspace(0, 2*np.pi, 200, endpoint=False)
x_monza = 1500 * np.cos(t) + 150 * np.cos(5*t)
y_monza = 500 * np.sin(t) + 100 * np.sin(4*t)
w_monza = np.full_like(x_monza, 13.0)

with open('tracks/monza_simple.csv', 'w') as f:
    f.write('x,y,width\n')
    for xi, yi, wi in zip(x_monza, y_monza, w_monza):
        f.write(f'{xi:.2f},{yi:.2f},{wi:.2f}\n')

print("Done")

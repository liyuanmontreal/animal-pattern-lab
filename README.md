#  Animal Pattern morphospace space

A generative morphospace of animal skin/coat patterns, implemented in Python + Streamlit.

## How to run :
pip install -r requirements.txt
streamlit run app.py



---


## Generative Mechanisms Behind Animal Patterns

This document summarizes the simplified mathematical or geometric models used in **Animal Pattern Lab** to approximate biological pattern formation mechanisms.

The goal is not exact biological simulation but **minimal generative expressions** capturing the essence of each system.

---

### 1. Reaction–Diffusion (Turing Model)

Used for:  
**cats, leopards, tropical fish, some snakes**

Patterns arise from two interacting morphogens:

- Activator (self-enhancing, slow diffusion)
- Inhibitor (fast diffusion, suppresses activator)

We use the **Gray–Scott** formulation:

$
\frac{\partial U}{\partial t} = D_u \nabla^2 U - UV^2 + F(1-U)
$

$
\frac{\partial V}{\partial t} = D_v \nabla^2 V + UV^2 - (F+k)V
$

Produces: stripes, spots, reticulations (“clouded” patterns).

---

### 2. Patchwork / Pigment Island Model

Used for:  
**dogs (piebald), seals, orcas**

Biological basis:  
Pigment cells fail to fully migrate during development.

Simplified model:

- Seed random circular pigment regions  
- Fill the rest with background color  

$
I(x,y) = 
\begin{cases}
1 & (x-x_i)^2 + (y-y_i)^2 \le r_i^2 \\ 
0 & \text{otherwise}
\end{cases}
$

Produces: blotches, irregular patches, cow-pattern-like markings.

---

### 3. Elongated Turing (Snake Bands)

Snake patterns form on a short embryo, then the body lengthens.

Model:

1. Generate a base RD pattern  
2. Stretch it along one axis  

$
P_{snake}(x,y) = P(x, y/s)
$

Produces: snake dorsal bands, diamonds, and elongated spots.

---

### 4. Gaussian Eyespot Model (Butterflies)

Wing patterns emerge from border signaling centers.

Model:

$
I(x,y) = \sum_i \exp\left( -\frac{(x-x_i)^2+(y-y_i)^2}{2\sigma_i^2} \right)
$

Enforce bilateral symmetry:

$
I_{\text{sym}} = \frac{I(x,y) + I(-x,y)}{2}
$

Produces: concentric eyespots on butterfly wings.

---

### 5. Sinusoidal Stripe Model

Used for:  
**zebras, horses, bird feathers**

$
I(x) = H(\sin(\omega x))
$

Where \(H\) is a step function.

Produces: bands with nearly uniform spacing.

---

### 6. Voronoi Plate Models (Turtles, Giraffes)

## Turtles — shell plates  
Voronoi cells simulate bony scutes.

## Giraffes — polygonal patches  
Poisson-Voronoi + darkened edges:

$
\text{edge mask} = (neighbor\_cell \neq current\_cell)
$

Produces irregular polygonal networks.

---

### 7. Coral / Fungus Branching (Growth Front)

Local diffusion average + adaptive threshold:

$
I_{t+1} = \Theta\left( \frac{I_t + N(I_t)}{5} - \tau \right)
$

Produces: branching, maze-like structures.

---

### 8. Diffusion-Limited Aggregation (DLA)

Used for:  
**fungal colonies, mold-like patterns**

Particles perform random walks and stick upon contact.

Produces dendritic fractal clusters.

---

### 9. Spiraled Shell Patterns (1D CA + Log Spiral)

Shells imprint a 1D generative rule as they grow:

1. Generate a **1D cellular automaton**  
2. Wrap the result onto a logarithmic spiral:

$
r = ae^{b\theta}
$

Produces repetitive or chaotic shell markings.

---

### 10. Interference / Structural Colors

Used for:  
**cephalopods, iridescent fish**

Simulate thin-film interference:

$
I = \sin^2\left(\frac{2\pi d}{\lambda}\right)
$

Where \(d(x,y)\) varies slowly.

Produces shimmering, angle-dependent stripes.

---

### 11. Octopus Dynamic Skin Snapshot

Chromatophores are neuron-controlled.

Model:

$
I(x,y) = \sin(2\pi (kx + \alpha y)) + A e^{-d^2/\sigma^2} + \epsilon
$

Produces: traveling waves, flashing patches.

---

### Summary

These models represent **core mechanisms** of biological patterning:

| Mechanism | Examples |
|----------|----------|
| Reaction–Diffusion | cats, fish |
| Pigment migration | dogs, seals |
| Plate segmentation | turtles |
| Polygonal networks | giraffes |
| Periodic activators | zebras, birds |
| Spiral growth | mollusks |
| Fractal aggregation | fungi |
| Neural waves | octopus |

Together they form an exploratory **morphospace of animal patterns**.



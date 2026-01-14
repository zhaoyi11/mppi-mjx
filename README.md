# MPPI
To use the code, first install the packages with

```
conda create ---name mppi-mujoco python==3.10
conda activate mppi-mujoco
# install mujoco-mjx, jax, flax
pip install mujoco-mjx
pip install "jax[cuda12]"
pip install flax
```

To run the code
```
python3 mppi.py
```

When the hand starting to move, You can rotate the cube by first double left clicking the cube and dragging it while holding the Ctrl key.


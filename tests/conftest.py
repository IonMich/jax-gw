"""Scientific tests construct float64 positions before evaluating short arms."""
import jax

jax.config.update("jax_enable_x64", True)

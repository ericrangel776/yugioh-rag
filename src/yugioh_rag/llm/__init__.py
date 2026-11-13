"""LLM provider interface.

All LLM calls go through the interface defined here. Each vendor SDK is imported
only inside its own provider module, so the model can be swapped.
"""

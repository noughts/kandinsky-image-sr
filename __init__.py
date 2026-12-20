"""ComfyUI entry point for installs from a Git checkout."""


async def comfy_entrypoint():
    from .comfyui import comfy_entrypoint as create_extension

    return await create_extension()

"""synaptext_sdk: what a method env (Python >= 3.8, the method's own pinned packages) uses of the toolkit.

Standard library only, and it never imports `synaptext` (whose modules need a newer Python than some method envs
have). It holds the control registry (`synaptext_sdk.controls`, docs/plugins.md) and the view builder runner
(`synaptext_sdk.views`, docs/views.md); the rest of the dev-layer SDK
(docs/design/dev-layer.md 3.2) comes in a later release.
"""

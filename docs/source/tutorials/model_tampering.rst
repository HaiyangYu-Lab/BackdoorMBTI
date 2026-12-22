Model Tampering Attacks
=======================

Model tampering attacks modify the parameters of an already trained model
instead of poisoning its training data. BackdoorMBTI implements this family
under ``backdoormbti/attacks/model_tampering`` and treats
``model_tampering`` as its own modality in ``backdoormbti/configs/settings.py``,
so batch training picks it up like any other attack.

TBT (Tampered-Backdoored Training)
----------------------------------

TBT ships with ``model_tampering_batch_train.py``, which loads a clean
checkpoint, optionally quantizes it (for example to 8 bits), applies the
tampering algorithm, and saves clean and backdoored models plus metrics:

.. code-block:: bash

   python backdoormbti/batch_train/model_tampering_batch_train.py \
       -c backdoormbti/configs/attacks/model_tampering/tbt.yaml

Key configuration options (see
``backdoormbti/configs/attacks/model_tampering/tbt.yaml``):

- ``tbt_enable_quantization`` / ``tbt_quantization_bits``: quantize the model
  before tampering so clean and tampered pairs share identical preprocessing.
- ``tbt_trigger_start`` / ``tbt_trigger_end``: pixel region of the injected
  trigger patch.
- ``tbt_tamper_layer``: fully qualified parameter, for example ``fc.weight``,
  whose weights are searched and tampered.
- ``tbt_search_method`` / ``tbt_search_topk``: activation-delta search strategy
  that ranks candidate weight indices for tampering.
- ``tbt_trigger_optimization_steps`` / ``tbt_tbs_steps``: optimization budget
  for the trigger pattern and the backdoored solver.

The attack class is importable without touching image-attack dependencies:

.. code-block:: python

   from attacks.model_tampering import TBT

Attack metadata is available for evaluation pipelines through
``snake_to_camel("tbt") == "TBT"`` in ``backdoormbti/utils/wrapper.py``.

Adding a new model-tampering attack
-----------------------------------

Subclass ``ModelTamperingBase`` and implement ``tamper_model(model)``. Register
the attack in ``backdoormbti/attacks/model_tampering/__init__.py`` and list its
slug in ``ATTACKS["model_tampering"]`` within
``backdoormbti/configs/settings.py``. The lazy-import registry means new
members never slow down package import or require image/audio dependencies.

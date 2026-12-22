def test_image_badnet_can_be_imported_without_text_attack_dependencies():
    from attacks.image import BadNet

    assert BadNet.__name__ == "Badnet"


def test_model_tampering_tbt_can_be_imported_without_image_poisoning_path():
    from attacks.model_tampering import TBT

    assert TBT.__name__ == "TBT"

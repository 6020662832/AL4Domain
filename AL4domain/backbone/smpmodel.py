import segmentation_models_pytorch as smp


class SMPModelFactory:
    def __init__(self, encoder="resnet34", encoder_weights="imagenet", in_channels=3, classes=2):
        self.encoder = encoder
        self.encoder_weights = encoder_weights
        self.in_channels = in_channels
        self.classes = classes

    def get_model(self, model_name: str):
        model_name = model_name.lower()

        if model_name == "unet":
            return smp.Unet(
                encoder_name=self.encoder,
                encoder_weights=self.encoder_weights,
                in_channels=self.in_channels,
                classes=self.classes
            )
        elif model_name == "unet++":
            return smp.UnetPlusPlus(
                encoder_name=self.encoder,
                encoder_weights=self.encoder_weights,
                in_channels=self.in_channels,
                classes=self.classes
            )
        elif model_name == "fpn":
            return smp.FPN(
                encoder_name=self.encoder,
                encoder_weights=self.encoder_weights,
                in_channels=self.in_channels,
                classes=self.classes
            )
        elif model_name == "deeplabv3plus":
            return smp.DeepLabV3Plus(
                encoder_name=self.encoder,
                encoder_weights=self.encoder_weights,
                in_channels=self.in_channels,
                classes=self.classes
            )
        elif model_name == "pspnet":
            return smp.PSPNet(
                encoder_name=self.encoder,
                encoder_weights=self.encoder_weights,
                in_channels=self.in_channels,
                classes=self.classes
            )
        elif model_name == "linknet":
            return smp.Linknet(
                encoder_name=self.encoder,
                encoder_weights=self.encoder_weights,
                in_channels=self.in_channels,
                classes=self.classes
            )
        else:
            raise ValueError(f"Unsupported model name: {model_name}")
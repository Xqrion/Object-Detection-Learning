from torch import nn


class XrionLoss(nn.Module):
    def __init__(self):
        super(XrionLoss, self).__init__()
        #均方根和交叉熵两种计算
        self.localization_loss = nn.MSELoss()
        self.classification_loss = nn.CrossEntropyLoss()

    #predict [batch, 8], 最后loss也是batch的loss
    def forward(self, predict, target):
        predict_localization = predict[:, 0:4]#左开右闭
        predict_classification = predict[:, 4:8]
        target_localization = target[:, 0:4]
        target_classification = target[:, 4:8]

        localization_loss = self.localization_loss(predict_localization, target_localization)
        classification_loss = self.classification_loss(predict_classification, target_classification)
        return localization_loss + classification_loss









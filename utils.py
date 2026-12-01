from sklearn.metrics import roc_auc_score, accuracy_score
import numpy as np


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val
        self.count += n
        self.avg = float(self.sum) / self.count


class Metric(object):
    def __init__(self, threshold=0.5):
        self.reset()
        self.threshold = threshold
        self.epsilon = 1e-5

    def reset(self):
            self.y_true = []
            self.y_pred = []   
            self.y_score = []  

    def update(self, y, pred_label, score):
        # self.y_true.append(y)
        # self.y_pred.append(pred_label)
        # self.y_score.append(score)

        self.y_true.extend(y)
        self.y_pred.extend(pred_label)
        self.y_score.extend(score)

    def round_pre(self, p):
        for i in p:
            if i >= self.threshold:
                self.pre_round.append(1)
            else:
                self.pre_round.append(0)

    def get_acc(self):
        return accuracy_score(self.y_true, self.y_pred)

    def get_auc(self):
        if len(set(self.y_true)) < 2:
            return float("nan")  # 或 0.5
        return roc_auc_score(self.y_true, self.y_score)

    def get_pre(self):
        """
        返回正类 score（用于 AUC / ROC / DCA）
        """
        return self.y_score


    def get_true(self):
        return self.y_true


    def get_confusion_matrix(self):
        tp = fp = fn = tn = 0

        for yt, yp in zip(self.y_true, self.y_pred):
            if yp == 1 and yt == 1:
                tp += 1
            elif yp == 1 and yt == 0:
                fp += 1
            elif yp == 0 and yt == 1:
                fn += 1
            elif yp == 0 and yt == 0:
                tn += 1

        return [[tp, fp], [fn, tn]]


    def get_metric(self):
        [[tp, fp], [fn, tn]] = self.get_confusion_matrix()
        result = {}
        # result['auc'] = self.get_auc()
        result['acc'] = self.get_acc()
        result['recall'] = (float(tp) + self.epsilon) / (tp + fn + self.epsilon)
        result['spec'] = (float(tn) + self.epsilon) / (tn + fp + self.epsilon)
        result['pre'] = (float(tp) + self.epsilon) / (tp + fp + self.epsilon)
        result['f1'] = (2 * result['recall'] * result['pre'] + self.epsilon) / (
                    result['recall'] + result['pre'] + self.epsilon)
        print("metric:", result)
        return [result['acc'],result['recall'], result['spec'], result['pre'], result['f1']]


class AvgResult(object):
    def __init__(self):
        self.result = []

    def update(self, r):
        self.result.append(r)

    def get(self):
        self.result_array = np.array(self.result)
        self.avg_result = np.average(self.result_array, axis=0)
        return self.avg_result

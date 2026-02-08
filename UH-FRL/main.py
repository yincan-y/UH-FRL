import os
import copy
import torch
import numpy as np
import torch.optim as optim
from utils.LoggerFactory import get_logger
from models import HGNN, HGCL
from models.HGNN import HGclassifier
from utils.datautils import load_dataset
from sklearn.model_selection import KFold
import utils.hypergraph_utils_my as hgutmy
from utils.hypergraph_utils_my import dataset_u
from utils.baseUtils import calculate_all_metrics
from torch.utils.data import TensorDataset, DataLoader
from args import parse_args

logger = get_logger()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def train_model(model, optimizer, scheduler, dataloader, num_epochs, print_freq, args):

    min_loss = 99999999999
    for epoch in range(num_epochs):
        if epoch % print_freq == 0:
            print('-' * 20)
            print(f'Epoch {epoch}/{num_epochs - 1}')
        # Each epoch has a training and validation phase
        scheduler.step()
        model.train()
        optimizer.zero_grad()
        for batch_fts, batch_G, batch_G_N, batch_H, batch_H_N, batch_lbls in dataloader:
            Positive_X, Negative_X, gmf, mu, sigma = model(batch_fts, batch_G, batch_G_N)
            loss = model.Contrast_loss(Positive_X, Negative_X, mean=True)
            loss = loss + args.delta * model.group_Contrast_loss(Positive_X, Negative_X, batch_H, batch_H_N,
                                                                     mean=True)
        if loss < min_loss:
            min_loss = loss
            best_model_wts = copy.deepcopy(model.state_dict())
        if epoch % print_freq == 0:
            print(f'Loss {loss}  Best val Loss so far: {min_loss:.4f}')
            print('-' * 20)
        loss.backward()
        optimizer.step()
    model.load_state_dict(best_model_wts)
    return model


def train_classifier(HGCL, classifier, criterion, optimizer, scheduler, train_loader, test_loader, num_epochs):
    best_acc = 0

    for epoch in range(num_epochs):
        running_loss = 0
        running_corrects = 0
        classifier.train()
        for batch_fts, batch_G, batch_G_N, batch_H, batch_H_N, batch_lbls in train_loader:
            optimizer.zero_grad()
            with torch.enable_grad():

                Positive_X, _, gmf, mu, sigma = HGCL(batch_fts, batch_G, batch_G_N)
                outputs,x_shape_train = classifier(Positive_X)
                loss = criterion(outputs, batch_lbls)
                _, preds = torch.max(outputs, 1)
                loss.backward()
                optimizer.step()
        # statistics
        running_loss += loss.item() * batch_fts.size(0)
        running_corrects += torch.sum(preds == batch_lbls)

        true_labels = batch_lbls.cpu().numpy() if batch_lbls.is_cuda else batch_lbls.numpy()
        predicted_labels = preds.cpu().numpy() if preds.is_cuda else preds.numpy()

        train_acc, train_f1, train_sen, train_spe, train_auc, train_pre = calculate_all_metrics(true_labels, predicted_labels)

        classifier.eval()  # Set model to evaluate mode
        for test_fts, test_G, test_G_N, test_H, test_H_N, test_lbls in test_loader:
            optimizer.zero_grad()
            with torch.no_grad():
                test_Positive_X, _, gmf, mu, sigma = HGCL(test_fts, test_G, test_G_N)
                outputs, x_shape_test = classifier(test_Positive_X)
                test_loss = criterion(outputs, test_lbls)
                _, preds = torch.max(outputs, 1)
        true_labels = test_lbls.cpu().numpy() if test_lbls.is_cuda else test_lbls.numpy()
        test_preds = preds.cpu().numpy() if preds.is_cuda else preds.numpy()

        test_acc, test_f1, test_sen, test_spe, test_auc, test_pre = calculate_all_metrics(true_labels, test_preds)
        if test_acc > best_acc:
            best_acc = test_acc
            best_f1 = test_f1
            best_sensitivity = test_sen
            best_specificity = test_spe
            best_auc = test_auc
            best_pre = test_pre
        print(
            f'Epoch {epoch}/{num_epochs - 1} train_loss {loss} train_acc {train_acc}  acc: {test_acc} sen: {test_sen} spe: {test_spe} f1: {test_f1} best_Acc: {best_acc:}')
        print('-' * 50)
    scheduler.step()
    return best_acc, best_f1, best_sensitivity, best_specificity, best_auc, best_pre


def _main():
    # 记录开始时间
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    args = parse_args()
    set_seed(args.seed)
    ##加载数据
    path = args.dataset

    adj, features, labels = load_dataset(path, balence_weights=False, normalized='sys', diffusion=None,
                                         task=args.task)
    data_H, data_H_N = dataset_u(features, cluster_num=args.cluster_num)

    data_G = hgutmy.data_generate_G_from_H(data_H)
    data_G_N = hgutmy.data_generate_G_from_H(data_H_N)


    shuffle_indices = np.random.permutation(features.shape[0])

    shuffled_features = features[shuffle_indices]
    shuffled_labels = labels[shuffle_indices]
    data_H = data_H[shuffle_indices]
    data_H_N = data_H_N[shuffle_indices]
    data_G = data_G[shuffle_indices]
    data_G_N = data_G_N[shuffle_indices]

    n_class = int(shuffled_labels.max()) + 1
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    lbls = torch.tensor(shuffled_labels, dtype=torch.long).to(device)
    data_G = torch.tensor(data_G, dtype=torch.float).to(device)
    data_G_N = torch.tensor(data_G_N, dtype=torch.float).to(device)
    data_H = torch.tensor(data_H, dtype=torch.float).to(device)
    data_H_N = torch.tensor(data_H_N, dtype=torch.float).to(device)
    fts = torch.tensor(data_H, dtype=torch.float).to(device)

    dataset = TensorDataset(fts, data_G, data_G_N, data_H, data_H_N, lbls)

    dataloader = DataLoader(dataset, batch_size=args.batch_size,
                              shuffle=False)

    kfold = KFold(n_splits=args.kfold, shuffle=True, random_state=args.seed)
    acc = np.zeros((args.kfold, 1))
    sen = np.zeros((args.kfold, 1))
    spe = np.zeros((args.kfold, 1))
    auc = np.zeros((args.kfold, 1))
    f1 = np.zeros((args.kfold, 1))
    pre = np.zeros((args.kfold, 1))

    for fold, (train_index, test_index) in enumerate(kfold.split(shuffled_features)):
        model_ft = HGNN(in_ch=fts.shape[2],
                        n_class=n_class,
                        n_hid=args.hidden,
                        out_ft=args.out_ft,
                        rule_num=args.k,
                        dropout=args.dropout)

        model_ft = model_ft.to(device)
        hgcl = HGCL(model_ft, args.proj_dim, args.tau, args.num_negs)
        hgcl = hgcl.to(device)

        optimizer = optim.Adam(hgcl.parameters(), lr=args.lr_contrast,
                               weight_decay=args.weight_decay_contrast)
        schedular = optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=args.gamma)

        model = train_model(hgcl, optimizer, schedular, dataloader, num_epochs=args.epochs, \
                            print_freq=args.print_freq, \
                            args=args)

        train_loader = DataLoader(torch.utils.data.Subset(dataset, train_index), batch_size=args.batch_size,
                                  shuffle=True)
        test_loader = DataLoader(torch.utils.data.Subset(dataset, test_index), batch_size=args.batch_size,
                                 shuffle=True)

        criterion = torch.nn.CrossEntropyLoss()

        classifier = HGclassifier(model.HGNN.out_ft, n_class=2)
        classifier = classifier.to(device)
        optimizer_classifier = optim.AdamW(classifier.parameters(), lr=args.lr_classifier,
                                           weight_decay=args.weight_decay_classifier)
        schedular_classifier = optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones,
                                                              gamma=args.gamma)

        acc[fold, 0], f1[fold, 0], sen[fold, 0], spe[fold, 0], auc[fold, 0], pre[fold,0] = train_classifier(model, classifier, criterion, optimizer_classifier, schedular_classifier,
                                        train_loader, test_loader, num_epochs=args.epochs)
        print("acc = ",acc[fold,0],"  sen = ",sen[fold,0],"  spe = ",spe[fold,0],"  auc = ",auc[fold,0],"  f1 = ",f1[fold,0],"  pre = ",pre[fold,0])


if __name__ == '__main__':
    _main()
"""Default training and evaluation configurations."""
SPLIT_SEED = 31
CAP = 100_000
BATCH = 48
STEPS, WARM = 48, 16
R, K = 8, 16
LR, MIN_LR = .002, .00005
RECIPE = {
    'TON-IoT': dict(epochs=150, patience=None, scheduler='constant', checkpoint='f1', early_stop='none'),
    'UNSW-NB15': dict(epochs=60, patience=20, scheduler='cosine', checkpoint='auc', early_stop='selected'),
    'IoT-23': dict(epochs=60, patience=20, scheduler='cosine', checkpoint='auc', early_stop='either'),
}
EXTRA = ('NF-CSE-CIC-IDS2018-v3', 'CICIDS-2017', 'NF-ToN-IoT-v3')
for name in EXTRA:
    RECIPE[name] = dict(epochs=60, patience=20, scheduler='cosine', checkpoint='f1', early_stop='selected')
DATASET_SLUGS = {
 'TON-IoT':'arnobbhowmik/ton-iot-network-dataset',
 'UNSW-NB15':'mrwellsdavid/unsw-nb15',
 'IoT-23':'surajsooraj26/iot-23',
 'NF-CSE-CIC-IDS2018-v3':'asdibnufvsd/nf-cse-cic-ids2018-v3',
 'CICIDS-2017':'bertvankeulen/cicids-2017',
 'NF-ToN-IoT-v3':'seyhed/nf-ton-iot-v3',
}

@REM .venv/Scripts/Activate.ps1  
python train.py --dataset cifar10-lt --imbalance_factor 200 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --seed 42
@REM python train.py --dataset cifar10-lt --imbalance_factor 200 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg upgrad --seed 42
@REM python train.py --dataset cifar10-lt --imbalance_factor 200 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg nupgrad --seed 42
@REM python train.py --dataset cifar10-lt --imbalance_factor 200 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg pnupgrad --seed 42
@REM python train.py --dataset cifar10-lt --imbalance_factor 200 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg mean --seed 42
python train.py --dataset cifar10-lt --imbalance_factor 100 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --seed 42
@REM python train.py --dataset cifar10-lt --imbalance_factor 100 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg upgrad --seed 42
@REM python train.py --dataset cifar10-lt --imbalance_factor 100 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg nupgrad --seed 42
@REM python train.py --dataset cifar10-lt --imbalance_factor 100 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg pnupgrad --seed 42
@REM python train.py --dataset cifar10-lt --imbalance_factor 100 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg mean --seed 42
python train.py --dataset cifar10-lt --imbalance_factor 50 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --seed 42
@REM python train.py --dataset cifar10-lt --imbalance_factor 50 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg upgrad --seed 42
@REM python train.py --dataset cifar10-lt --imbalance_factor 50 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg nupgrad --seed 42
@REM python train.py --dataset cifar10-lt --imbalance_factor 50 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg pnupgrad --seed 42
@REM python train.py --dataset cifar10-lt --imbalance_factor 50 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg mean --seed 42
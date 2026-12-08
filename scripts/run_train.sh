CUDA_VISIBLE_DEVICES=2,3 

/home/kevinyang81/miniconda3/envs/emg2qwerty/bin/python -m emg2qwerty.train \
    model="cnn_lstm_ctc" user="single_user" \
    trainer.accelerator=gpu trainer.devices=2 +trainer.strategy=ddp \
    batch_size=16
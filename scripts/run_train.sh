python -m emg2qwerty.train \
    model="cnn_lstm_ctc" \
    user="single_user" \
    trainer.accelerator=gpu trainer.devices=1
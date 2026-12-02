import torch

class Autoencoder(torch.nn.Module):
    def __init__(
            self,
            channels,
            activation=torch.nn.ReLU):
        super().__init__()
        ## YOUR CODE HERE
        self.encoder = self._build_layers(channels, activation)
        self.decoder = self._build_layers(channels[::-1], activation)

    @staticmethod
    def _build_layers(channels, activation):
        layers = []
        for index, (input_size, output_size) in enumerate(zip(channels, channels[1:])):
            layers.append(torch.nn.Linear(input_size, output_size))
            if index < len(channels) - 2:
                layers.append(activation())
        return torch.nn.Sequential(*layers)

    def __forward_kernel(self, signal):
        input_shape = signal.shape
        ## YOUR CODE HERE
        res = self.decoder(self.encoder(signal.flatten(start_dim=1)))
        res = res.reshape(input_shape)
        return res

    def forward(self, batch):
        ## YOUR CODE HERE
        batch['signals'] = {'reconstruction': self.__forward_kernel(batch['data']['image'])}
        return batch

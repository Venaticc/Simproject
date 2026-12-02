import numpy as np
import matplotlib.pyplot as plt


LySpec = np.load('LySpec32x32.npy', allow_pickle=True)
lsshape = LySpec.shape

def LySpecDecoder(LySpec, lambda_index=0, ext=(0, 2*np.pi, 0, 2*np.pi), color='gray'):

    lambda_itable = np.zeros(lsshape)
    max_val = 0

    for i in range(LySpec.shape[1]):
        for j in range(LySpec.shape[0]):
            lambda_itable[j, i] = LySpec[j, i][lambda_index]
            if LySpec[j, i][lambda_index] > max_val:
                max_val = LySpec[j, i][lambda_index]

    plt.imshow(lambda_itable, cmap=color, extent=ext, interpolation=None, origin='lower')
    plt.colorbar()
    plt.show()

def LymaxDecoder(lambda_1table):
    ext = (0, 2*np.pi, 0, 2*np.pi)
    color = 'gray'

    plt.imshow(lambda_1table, cmap=color, extent=ext, interpolation=None, origin='lower')
    plt.colorbar()
    plt.show()

LySpecDecoder(LySpec, color='gray')
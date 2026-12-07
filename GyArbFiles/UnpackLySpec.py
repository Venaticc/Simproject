import numpy as np
import matplotlib.pyplot as plt


LySpec = np.load('LySpec64x64.npy', allow_pickle=True)
EdTable = np.load('EdTableRK464x64.npy')

if LySpec.shape != EdTable.shape:
    raise ValueError('LySpec and EdTable must have the same shape')


def HeatMapPlot(table, ext=(0, 2*np.pi, 0, 2*np.pi), color='gray'):
    plt.imshow(table, cmap=color, extent=ext, interpolation=None, origin='lower')
    plt.colorbar()
    plt.show()

def LySpecDecoder(LySpec, lambda_index=0, ext=(0, 2*np.pi, 0, 2*np.pi), color='gray', show=False):
    lambda_itable = np.zeros(LySpec.shape)

    for i in range(LySpec.shape[1]):
        for j in range(LySpec.shape[0]):
            lambda_itable[j, i] = LySpec[j, i][lambda_index]

    if show:
        HeatMapPlot(lambda_itable, ext=ext, color=color)
        return lambda_itable
    else:
        return lambda_itable


def LymaxDecoder(lambda_1table, ext=(0, 2*np.pi, 0, 2*np.pi), color='gray'):
    HeatMapPlot(lambda_1table, ext, color)


def EdTableStDevDecoder(lambda_1table, ext=(0, 2*np.pi, 0, 2*np.pi), color='gray'):
    HeatMapPlot(lambda_1table, ext, color)



def LySpecChaos(LySpec, ext=(0, 2*np.pi, 0, 2*np.pi), color='gray'):
    lambda_1table = LySpecDecoder(LySpec, show=True)

    l1tshape = lambda_1table.shape

    for i in range(l1tshape[1]):
        for j in range(l1tshape[0]):
            if lambda_1table[j, i] == 0:
                pass
            elif lambda_1table[j, i] > 0:
                lambda_1table[j, i] = 100
            elif lambda_1table[j, i] < 0:
                lambda_1table[j, i] = -100

    HeatMapPlot(lambda_1table, ext, color)

# z-score ??
def Standardize(table, ddof=0):
    table_stdev = np.std(table, ddof=ddof)
    table_mean = np.mean(table)
    print(table_mean, table_stdev)
    table = (table - table_mean) / table_stdev
    return table

def Normalize(table):
    table_min = np.min(table)
    table_max = np.max(table)
    print(table_min, table_max)
    table = (table - table_min) / (table_max - table_min)
    return table

def Equalize(table):
    table_min = np.min(table)
    table_max = np.max(table)
    table = (table - table_min) / table_max
    return table


def StandardizeLySpecEdTable(LySpec, EdTable, ext=(0, 2*np.pi, 0, 2*np.pi), color='gray', ddof=0):
    lambda_1table = LySpecDecoder(LySpec, show=False)
    lambda_1table = Standardize(lambda_1table, ddof=ddof)
    EdTable = Standardize(EdTable, ddof=ddof)
    diff = lambda_1table - EdTable
    HeatMapPlot(diff, ext, color)

def NormalizeLySpecEdTable(LySpec, EdTable, ext=(0, 2*np.pi, 0, 2*np.pi), color='gray'):
    lambda_1table = LySpecDecoder(LySpec, show=False)
    lambda_1table = Normalize(lambda_1table)
    EdTable = Normalize(EdTable)
    diff = lambda_1table - EdTable
    HeatMapPlot(diff, ext, color)

def EqualizeLySpecEdTable(LySpec, EdTable, ext=(0, 2*np.pi, 0, 2*np.pi), color='gray'):
    lambda_1table = LySpecDecoder(LySpec, show=False)
    lambda_1table = Equalize(lambda_1table)
    EdTable = Equalize(EdTable)
    ratio = lambda_1table / EdTable
    HeatMapPlot(ratio, ext, color)


HeatMapPlot(np.load('EdTableRK464x64.npy'), color='hot')
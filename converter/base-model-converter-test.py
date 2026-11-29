import sys
import struct
import time
import numpy as np
import torch
base = __import__('base-model-converter')
writeQuantizedQ40Tensor = base.writeQuantizedQ40Tensor
writeQuantizedQ80Tensor = base.writeQuantizedQ80Tensor
writeF16Tensor = base.writeF16Tensor
writeF32Tensor = base.writeF32Tensor

TEMP_FILE_NAME = 'writer-test.temp'

def readBase64FromFile(path):
    with open(path, 'rb') as file:
        return file.read().hex()

def testWriteQuantizedQ40Tensor():
    EXPECTED_OUTPUT = '7e346345a692b89665b2c5790537876e598aaa366d988876a898b8d788a98868ce660c66f6b3a88cba5ce9a871987ba9cc5bcaaa760c1eb556a4455b747b6b9504968828ef2a8d7c1db5c6be3764799e66db6d8e76463126a30e4333cad7a4f645947c6cf97f9de086d468c8d535a6ba7dc799d3d0c657bab6799468cad8bb349eb7d7635c7c798998696bb38e4085a9eb34444ba96a7f8ba7b2b42d746a96cf9660aeb4499d8708ad5c7b9a7558947645f3bbb6b0346a656887ad9a86059baac5c596ab781c703569bb8a4356a4bd58cb78736ba09759bb0e34a6274e827b957d7a67dfa86846955660d234b6d9d78a378094a8a8708a7a774ae92f8a36b8c999a9b77a7d958a69747c807963941235379886d69a7a8767b3a6a4ac71999760'

    torch.manual_seed(seed=1)
    tensor = torch.randn(32, 16)

    with open(TEMP_FILE_NAME, 'wb') as file:
        writeQuantizedQ40Tensor(file, tensor)

    contentBase64 = readBase64FromFile(TEMP_FILE_NAME)
    assert contentBase64 == EXPECTED_OUTPUT, f'Received: {contentBase64}'
    print('✅ writeQuantizedQ40Tensor')

def referenceQ40(x):
    x = x.to(torch.float32).numpy().astype(np.float32)
    groups = x.reshape(-1, 32)
    gmax = np.max(groups, axis=1)
    gmin = np.min(groups, axis=1)
    deltas = np.divide(np.where(-gmin > gmax, gmin, gmax), -8)
    deltas16 = deltas.astype(np.float16)
    ids = np.where(deltas != 0, 1.0 / deltas, 0)
    groups = np.clip(np.add(groups * ids[:, np.newaxis], 8.5), 0, 15).astype(int)
    combined = (groups[:, :16] & 0xF) | ((groups[:, 16:] & 0xF) << 4)
    out = b''
    for i in range(len(groups)):
        out += struct.pack('e16B', deltas16[i], *combined[i])
    return out

def referenceQ80(x):
    x = x.to(torch.float32).numpy().astype(np.float32)
    groups = x.reshape(-1, 32)
    gmax = np.max(groups, axis=1)
    gmin = np.min(groups, axis=1)
    deltas = np.where(-gmin > gmax, -gmin, gmax) / ((1 << 7) - 1)
    deltas16 = deltas.astype(np.float16)
    ids = np.where(deltas != 0, 1.0 / deltas, 0)
    groups8 = np.round(groups * ids[:, np.newaxis]).astype(np.int8)
    out = b''
    for i in range(len(groups8)):
        out += struct.pack('e32b', deltas16[i], *groups8[i])
    return out

def writeToBytes(writer, tensor):
    with open(TEMP_FILE_NAME, 'wb') as file:
        n = writer(file, tensor)
    with open(TEMP_FILE_NAME, 'rb') as file:
        data = file.read()
    assert n == len(data), f'Returned byte count {n} != file size {len(data)}'
    return data

def buildCases():
    torch.manual_seed(seed=2)
    mixed = torch.randn(64 * 32)
    mixed[:32 * 8] = 0
    return {
        'randn': torch.randn(256 * 32),
        'zero_blocks': mixed,
        'large': torch.randn(128 * 32) * 1000,
        'small': torch.randn(128 * 32) * 1e-6,
        'bf16': torch.randn(128 * 32).to(torch.bfloat16),
    }

def testQuantizedWritersMatchReference():
    for name, tensor in buildCases().items():
        assert writeToBytes(writeQuantizedQ40Tensor, tensor) == referenceQ40(tensor), f'Q40 mismatch: {name}'
        assert writeToBytes(writeQuantizedQ80Tensor, tensor) == referenceQ80(tensor), f'Q80 mismatch: {name}'
    print('✅ Q40/Q80 writers match reference')

def testFloatWritersMatchReference():
    torch.manual_seed(seed=3)
    tensor = torch.randn(1000)
    f32 = tensor.numpy().astype(np.float32)
    f16 = tensor.to(torch.float16).numpy().astype(np.float16)
    assert writeToBytes(writeF32Tensor, tensor) == struct.pack(f'{len(f32)}f', *f32), 'F32 mismatch'
    assert writeToBytes(writeF16Tensor, tensor) == struct.pack(f'{len(f16)}e', *f16), 'F16 mismatch'
    print('✅ F16/F32 writers match reference')

def runWriteQuantizedQ40TensorBenchmark():
    tensor = torch.randn(8192, 4096)
    t0 = time.time()
    with open(TEMP_FILE_NAME, 'wb') as file:
        writeQuantizedQ40Tensor(file, tensor)
    t1 = time.time()
    print(f'🕐 writeQuantizedQ40Tensor: {t1 - t0:.4f}s')

if __name__ == '__main__':
    testWriteQuantizedQ40Tensor()
    testQuantizedWritersMatchReference()
    testFloatWritersMatchReference()
    runWriteQuantizedQ40TensorBenchmark()

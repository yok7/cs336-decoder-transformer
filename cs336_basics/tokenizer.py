from __future__ import annotations


class ByteTokenizer:
    """一个无需训练的 byte-level tokenizer。

    速通阶段先不用 BPE：直接把 UTF-8 字节映射成 token id。
    优点是稳定、无外部依赖、中文英文都能处理；缺点是序列会比 BPE 更长。
    """

    pad_id = 0
    bos_id = 1
    eos_id = 2
    byte_offset = 3
    vocab_size = 259  # PAD/BOS/EOS + 256 个字节

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(byte + self.byte_offset for byte in text.encode("utf-8"))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = bytearray()
        for idx in ids:
            if idx in (self.pad_id, self.bos_id, self.eos_id):
                continue
            if self.byte_offset <= idx < self.byte_offset + 256:
                raw.append(idx - self.byte_offset)
        return raw.decode("utf-8", errors="replace")


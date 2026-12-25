# OMS fixture commands

All commands run from `provenancebench/records/sources/oms/` unless noted.
Tool: `model_signing` 1.1.1, installed with
`uv tool install --with certifi --with pyopenssl model-signing`
(the extra `--with` packages work around undeclared imports in the 1.1.1 wheel).

```bash
# 1. Key pair (test-only, not a secret)
openssl genpkey -algorithm EC -pkeyopt ec_paramgen_curve:P-256 \
  -out keys/fixture_private_key.pem
openssl pkey -in keys/fixture_private_key.pem -pubout \
  -out keys/fixture_public_key.pem

# 2. Sign the synthetic model directory -> Sigstore bundle
model_signing sign key \
  --private_key keys/fixture_private_key.pem \
  --signature bundle/model.sig \
  model

# 3. Verify original (success, exit 0)
model_signing verify key \
  --public_key keys/fixture_public_key.pem \
  --signature bundle/model.sig \
  model

# 4. Tamper one weight byte (offset 40: 0x0b -> 0xff)
cp model/weights.bin /tmp/oms_weights_original.bin
printf '\377' | dd of=model/weights.bin bs=1 seek=40 count=1 conv=notrunc status=none

# 5. Verify tampered model (failure, exit 1)
model_signing verify key \
  --public_key keys/fixture_public_key.pem \
  --signature bundle/model.sig \
  model

# 6. Restore original and verify again (success, exit 0)
cp /tmp/oms_weights_original.bin model/weights.bin
model_signing verify key \
  --public_key keys/fixture_public_key.pem \
  --signature bundle/model.sig \
  model

# 7. Bundle digest
sha256sum bundle/model.sig
```

Captured outputs live in `verification/`; extracted statement, subject, predicate,
and resources manifest live in `extracted/`.

Keys and signatures from OpenSSL 4.0.3, an implementation that shares no code with the library
L3i links, made for these tests and used nowhere else. `data.txt` is what every signature signs.

```sh
openssl genpkey -algorithm ML-DSA-87 -out ml-dsa-87.pem     # ML-DSA-65 and ED25519 alike
openssl genpkey -algorithm EC -pkeyopt ec_paramgen_curve:P-384 -out p384.pem        # and P-256
openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:3072 -out rsa3072.pem       # and 2048, 1024
openssl pkey -in KEY.pem -pubout -out KEY.pub.pem
openssl pkeyutl -sign -rawin -inkey KEY.pem -in data.txt -out KEY.sig        # ML-DSA, Ed25519
openssl dgst -sha384 -sign p384.pem -out p384.sig data.txt                   # -sha256 for P-256
openssl dgst -sha384 -sign rsa3072.pem -sigopt rsa_padding_mode:pss \
    -sigopt rsa_pss_saltlen:digest -out rsa3072.sig data.txt
openssl dgst -sha256 -sign rsa2048.pem -out rsa2048.sig data.txt             # PKCS#1 v1.5
```

`mlkem1024-p384.txt` holds three of the CFRG draft's vectors for the key agreement. The draft gives
each private key as seeds, which OpenSSL expanded to the form `exportSecret` gives:

```sh
openssl genpkey -algorithm ML-KEM-1024 -pkeyopt hexseed:SEED -provparam ml-kem.output_formats=priv-only \
    -outform DER | tail -c 3168
```

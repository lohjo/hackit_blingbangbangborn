# Features

Four features, in the order a poster travels through them.

| Feature | Drivable here | File |
| --- | --- | --- |
| Poster generation | no, needs provider keys | [poster-generation.md](poster-generation.md) |
| Bitmap conversion | yes, no network | [bitmap-conversion.md](bitmap-conversion.md) |
| Device delivery | yes, no network | [device-delivery.md](device-delivery.md) |
| OLED display client | no, needs hardware | [oled-display-client.md](oled-display-client.md) |

Start with device delivery. It is the fastest full loop and it exercises
bitmap conversion on the way through. Generation is the only part that
spends money, so leave it for last and only when the operator has said
the keys are live.

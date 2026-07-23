# Goal 18 component campaign

| Arm | Task | Ref p50 ms | Candidate p50 ms | Paired p50 | p10--p90 |
|---|---|---:|---:|---:|---:|
| current_identity | moe_compute_region_decode_m16_current_source_m5 | 0.251632 | 0.249664 | 0.998641x | 0.969397x--1.037056x |
| current_identity | moe_compute_region_decode_m32_current_source_m9 | 0.254880 | 0.254048 | 1.000967x | 0.969294x--1.051223x |
| current_identity | moe_w13_grouped_decode_m16_current_source_m5 | 0.150640 | 0.150560 | 1.000319x | 0.987395x--1.101807x |
| current_identity | moe_w13_grouped_decode_m32_current_source_m9 | 0.152464 | 0.150672 | 1.001158x | 0.997241x--1.200042x |
| current_identity | moe_w13_handoff_decode_m16_current_source_m5 | 0.168112 | 0.167648 | 0.999525x | 0.931186x--1.112106x |
| current_identity | moe_w13_handoff_decode_m32_current_source_m9 | 0.166160 | 0.166384 | 0.994631x | 0.948939x--1.056694x |
| direct | moe_compute_region_decode_m16 | 0.248896 | 0.243856 | 1.020243x | 0.998342x--1.077146x |
| direct | moe_compute_region_decode_m32 | 0.253152 | 0.245184 | 1.020617x | 0.990218x--1.062566x |
| direct | moe_w13_grouped_decode_m16 | 0.151264 | 0.150672 | 0.999789x | 0.986997x--1.190345x |
| direct | moe_w13_grouped_decode_m32 | 0.151600 | 0.150624 | 1.001264x | 0.987206x--1.205275x |
| direct | moe_w13_handoff_decode_m16 | 0.170880 | 0.161440 | 1.051645x | 0.992302x--1.115314x |
| direct | moe_w13_handoff_decode_m32 | 0.175312 | 0.167696 | 1.049509x | 0.991794x--1.149928x |
| direct_default | moe_w13_grouped_decode_m16 | 0.150880 | 0.150560 | 1.000845x | 0.998299x--1.200168x |
| direct_default | moe_w13_grouped_decode_m32 | 0.150624 | 0.150576 | 1.000531x | 0.987206x--1.161459x |
| direct_default | moe_w13_handoff_decode_m16 | 0.167840 | 0.160016 | 1.050820x | 1.011578x--1.096854x |
| direct_default | moe_w13_handoff_decode_m32 | 0.168304 | 0.159968 | 1.049857x | 1.001530x--1.095011x |
| identity | moe_compute_region_decode_m16 | 0.254032 | 0.253728 | 1.007781x | 0.946415x--1.076873x |
| identity | moe_compute_region_decode_m32 | 0.252000 | 0.251744 | 0.997144x | 0.949443x--1.036110x |
| identity | moe_w13_grouped_decode_m16 | 0.152368 | 0.150624 | 1.002967x | 0.992464x--1.117140x |
| identity | moe_w13_grouped_decode_m32 | 0.151056 | 0.150704 | 1.000421x | 0.986577x--1.189149x |
| identity | moe_w13_handoff_decode_m16 | 0.171328 | 0.168528 | 1.007105x | 0.950267x--1.062785x |
| identity | moe_w13_handoff_decode_m32 | 0.171056 | 0.168944 | 0.999640x | 0.959465x--1.055711x |
| registry | moe_compute_region_decode_m16 | 0.256608 | 0.272512 | 0.936690x | 0.812351x--0.987130x |
| registry | moe_compute_region_decode_m32 | 0.251920 | 0.267456 | 0.936990x | 0.803751x--0.976838x |
| registry | moe_w13_grouped_decode_m16 | 0.152000 | 0.150656 | 1.000106x | 0.986169x--1.171072x |
| registry | moe_w13_grouped_decode_m32 | 0.151504 | 0.150656 | 1.000000x | 0.895599x--1.137268x |
| registry | moe_w13_handoff_decode_m16 | 0.172240 | 0.181488 | 0.942145x | 0.863666x--0.988138x |
| registry | moe_w13_handoff_decode_m32 | 0.171728 | 0.182992 | 0.939075x | 0.842477x--0.966533x |
| reuse | moe_w13_handoff_decode_m16 | 0.169872 | 0.164112 | 1.028593x | 0.987557x--1.111935x |
| reuse | moe_w13_handoff_decode_m32 | 0.168464 | 0.164560 | 1.030376x | 0.991520x--1.111529x |

Graph checks: 20
Strict errors: 0

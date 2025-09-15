import itertools, subprocess

uses_imprv_3_1_values = ["True"]
uses_imprv_3_2_values = ["False"]
uses_imprv_3_3_values = ["False"]
d_high_values = [2, 3, 4, 5, 6]
d_low_values = [2]
complexity_treshold_values = [0.0, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0]
uses_mul_values = ["True", "False"]




product = itertools.product(uses_imprv_3_1_values, uses_imprv_3_2_values, uses_imprv_3_3_values,
                           d_high_values, d_low_values, complexity_treshold_values, uses_mul_values)
ind = 0
for p in product:
    i1,i2,i3,dh,dl,thr,mul = p
    ex_name = f'Curasao_ex01_{ind}'
    cmd = [
        "ns-train","kraquasplat-big",
        "--vis", "tensorboard", 
        "--data", "/home/fb/processed_data/Curasao/",
        "--output-dir", "/home/fb/outputs/", 
        "--project-name", "all_improvements",
        "--experiment-name", ex_name,
        "--pipeline.datamanager.complexity_map_path", "/home/fb/.cache/kraquasplat-maps",
        "--pipeline.datamanager.uses_imprv_3_1",i1,
        "--pipeline.model.uses_imprv_3_1",i1,
        "--pipeline.model.uses_imprv_3_2",i2,
        "--pipeline.model.uses_imprv_3_3",i3,
        "--pipeline.model.d_high",str(dh),
        "--pipeline.model.d_low",str(dl),
        "--pipeline.model.complexity_threshold",str(thr),
        "--pipeline.model.uses_mul",mul,
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd)
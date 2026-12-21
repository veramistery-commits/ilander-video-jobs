    log("=== INICIANDO JOB V5: MANHWA 2D + IDENTIDAD FACIAL INDIVIDUAL ===")
    vram_gb = detectar_vram_gb()
    guion, raw_tmp = sincronizar_insumos_github()
    validar_guion(guion)
    preparar_comfyui()
    validos_faceid = preparar_retratos_con_insightface(guion, raw_tmp)
    comfy_proc = iniciar_comfyui(vram_gb)

    try:
        estilo_pos = guion["estilo_positivo"]
        estilo_neg = guion["estilo_negativo"]
        personajes = guion["personajes"]

        refs_subidas = {}
        for pid in validos_faceid:
            pfile = REFS_DIR / f"{pid}.jpg"
            if pfile.exists():
                refs_subidas[pid] = subir_imagen_comfy(pfile)

        paginas_finales = []
        paginas_filtradas = [
            p for p in guion["paginas"]
            if PAGINAS_A_GENERAR is None or p["pagina"] in PAGINAS_A_GENERAR
        ]
        total_pags = len(paginas_filtradas)

        for idx_p, pag in enumerate(paginas_filtradas, 1):
            num = pag["pagina"]
            page_out = PAGES_DIR / f"pagina_{num:02d}.png"

            if not FORZAR_REGENERAR and page_out.exists() and page_out.stat().st_size > 50_000:
                log(f"--- Saltando Página {num:02d}/{total_pags:02d} (ya existe) ---")
                paginas_finales.append(Image.open(page_out).convert("RGB"))
                continue

            log(f"--- Procesando Página {num:02d}/{total_pags:02d} ---")
            paneles_rotulados = []

            for idx_v, vineta in enumerate(pag["vinetas"]):
                vid = vineta["id"]
                raw_path = RAW_PANELS_DIR / f"{vid}.png"
                w, h = RESOLUCIONES_SDXL[vineta["aspect"]]

                actores_ids = vineta["actores"]
                zonas = vineta.get("zonas", {})
                descripciones = []
                for aid in actores_ids:
                    ps = personajes[aid]
                    rect = zonas.get(aid)
                    ubicacion = "posición indicada por la composición"
                    if rect:
                        cx = (rect[0] + rect[2]) / 2
                        ubicacion = "lado izquierdo" if cx < 0.38 else ("lado derecho" if cx > 0.62 else "zona central")
                    descripciones.append(
                        f"{aid} ({ubicacion}): {ps['desc']}. Rasgos inmutables: {ps.get('rasgos_fijos','respetar identidad')}"
                    )
                actores_desc = " | ".join(descripciones)
                full_pos, full_neg = sanear_prompts(estilo_pos, estilo_neg, vineta["prompt"], actores_desc)

                actores_info = [
                    {"id": a, "comfy_file": refs_subidas[a], "mask_rect": zonas.get(a)}
                    for a in actores_ids if a in refs_subidas
                ]
                faltantes_faceid = [a for a in actores_ids if a not in refs_subidas]
                if faltantes_faceid:
                    log(f"AVISO: {vid} sin referencia FaceID para: {faltantes_faceid}")

                log(f"Generando viñeta {vid} (FaceID activos: {[a['id'] for a in actores_info]}) ...")
                wf = construir_grafo_faceid_regional(
                    full_pos, full_neg, actores_info, w, h, seed=9400 + num * 10 + idx_v
                )
                ejecutar_prompt_comfy(wf, raw_path)

                img_rot = rotular_vineta(raw_path, vineta["globos"])
                paneles_rotulados.append(img_rot)

            ensamblar_pagina(paneles_rotulados, page_out)
            paginas_finales.append(Image.open(page_out).convert("RGB"))
            with Image.open(page_out) as verify_page:
                verify_page.verify()
            log(f"Página {num:02d} compilada y verificada: {page_out.name}")

        if paginas_finales:
            pdf_out = PAGES_DIR / "Felix_y_Sonia_50_Anios_V5.pdf"
            paginas_finales[0].save(pdf_out, save_all=True, append_images=paginas_finales[1:])
            log(f"=== ÉXITO TOTAL V5: PDF de {len(paginas_finales)} páginas generado en {pdf_out} ===")

    finally:
        if comfy_proc is not None:
            comfy_proc.terminate()

if __name__ == "__main__":
    main()

# Evaluación de filtros macroeconómicos para los factores momentum y value en acciones estadounidenses

Raúl Solano Calabuig · Máster en Ciencia de Datos · Universitat Oberta de Catalunya

El trabajo estudia si un filtro macroeconómico mejora la exposición mensual al factor valor (HML) y al factor momentum (Mom). Se evaluaron cinco bloques cronológicos entre 1976 y 2000. El contraste de enero de 2001 a agosto de 2026 es exploratorio porque se había consultado ese periodo con otros modelos.

## Resultado principal

Los filtros macroeconómicos no mejoraron la exposición de forma fiable. Por ejemplo, el filtro de precios de HML pasó de un área bajo la curva ROC de 0,612 en 2006–2010 a 0,489 en 2011–2015. En ambos bloques hubo 23 meses favorables de 60.

En Mom, añadir la dispersión de los retornos de las industrias al ajuste por volatilidad redujo la volatilidad anualizada del 7,97 % al 6,64 % en el contraste exploratorio. La rentabilidad media aumentó solo en dos de cinco bloques. La ventaja acumulada dependió de enero de 2001.

## Comprobación sin descargar series de terceros

Desde la carpeta principal, con Python 3.12 y su biblioteca estándar, ejecuta

```bash
python comprobar_resumen.py
```

El programa lee las tablas agregadas, compara los dos ajustes de Mom y verifica la suma de meses por bloque. Esta comprobación no vuelve a entrenar los modelos.

## Guía de lectura

- [Diseño de los modelos M0–M3](M3/interacciones_regimen_guia_2026.py) y [análisis por familias](M3/reanalisis_1963_familias.py).
- [Resultados de HML por periodo](M3/resultados/explicacion_hml_por_periodo.csv) y [desglose bursátil](M3/resultados/cribado_bolsa_hml_metricas.csv).
- [Protocolo de la regla de Mom](M3/PROTOCOLO_FINAL_MOM_DISPERSION.md), [implementación](M3/contraste_final_mom.py) y [métricas](M3/resultados/prueba_final_mom_metricas.csv).
- [Pérdidas evitadas y ganancias cedidas](M3/resultados/explicacion_mom_por_periodo.csv) y [prueba con sombras](M3/comprobar_aporte_dispersion_mom.py).
- [Exploración inicial](exploracion_datos_tfm/) y [resultados agregados](M3/resultados/).

## Datos y alcance de la reproducción

Esta versión pública contiene el código de investigación, gráficos y resultados agregados. Se excluyen los archivos originales de terceros, los paneles de observaciones y las predicciones mensuales que incorporan retornos. Los ensayos históricos necesitan datos externos y archivos intermedios. El anexo de reproducción de la PEC3 documenta el entorno y las entradas de los cálculos principales.

Para consultar las fuentes originales se deben respetar las condiciones de cada proveedor.

| Fuente | Datos utilizados |
| --- | --- |
| [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | Factores diarios y mensuales, carteras de 49 industrias y carteras por valoración |
| [Reserva Federal de San Luis](https://www.stlouisfed.org/research/economists/mccracken/fred-databases) | FRED-MD de septiembre de 2026 y versiones históricas |
| [Cboe](https://www.cboe.com/us/options/market_statistics/historical_data/) | Ratio histórico de opciones de venta y compra |

Las versiones actuales de las fuentes pueden diferir de las utilizadas en la memoria. Los archivos de dependencias se encuentran en la raíz y en la carpeta de exploración. El trabajo tiene finalidad académica.

"""
SQL query templates for the electricity price prediction system.

All functions return SQL strings with %s placeholders (psycopg2 style).
No values are interpolated — callers must pass parameters via cursor.execute().

Schema reference:
  - psts_zj_new : model configuration, training, prediction tables
  - psts_zj_es  : special dates (holidays)
"""

# ---------------------------------------------------------------------------
# Model configuration queries
# ---------------------------------------------------------------------------

def query_model_config(model_id):
    """Query model main config from biz_price_model by id.

    Returns: id, name, model_type_id, province, city, version, status,
             remark, create_time, update_time, and the time_slots JSONB column.
    """
    return """
        SELECT id,
               name,
               model_type_id,
               province,
               city,
               version,
               status,
               remark,
               create_time,
               update_time,
               time_slots
          FROM psts_zj_new.biz_price_model
         WHERE id = %s
    """


def query_model_type():
    """Query all model types from biz_price_model_model_type.

    Returns: id, type_name, target_index_code, target_index_name, remark.
    """
    return """
        SELECT id,
               type_name,
               target_index_code,
               target_index_name,
               remark
          FROM psts_zj_new.biz_price_model_model_type
         ORDER BY id
    """


def query_src_all_index(model_type_id):
    """Query all available source indices for a model type.

    Returns: id, model_type_id, index_code, index_name, data_point,
             src_table_name, remark, create_time.
    """
    return """
        SELECT id,
               model_type_id,
               index_code,
               index_name,
               data_point,
               src_table_name,
               remark,
               create_time
          FROM psts_zj_new.biz_price_model_src_all_index
         WHERE model_type_id = %s
         ORDER BY id
    """


def query_src_index_selected(model_id):
    """Query selected source indices with correlation coefficients for a model.

    Returns: id, model_id, src_all_index_id, index_code, index_name,
             correlation_coefficient, lag_periods, data_point, src_table_name,
             is_selected, create_time.
    """
    return """
        SELECT id,
               model_id,
               src_all_index_id,
               index_code,
               index_name,
               correlation_coefficient,
               lag_periods,
               data_point,
               src_table_name,
               is_selected,
               create_time
          FROM psts_zj_new.biz_price_model_src_index
         WHERE model_id = %s
         ORDER BY id
    """


# ---------------------------------------------------------------------------
# Source / original data queries
# ---------------------------------------------------------------------------

def query_original_data(table_name, index_codes, start_date, end_date,
                        data_point, columns_str):
    """Query original data for given index codes and date range.

    Parameters
    ----------
    table_name : str
        Fully qualified table name (schema.table), e.g. 'psts_zj_new.biz_arithmetic_relevance_original_data'
    index_codes : list[str]
        List of index_code values to filter on. Placed into an IN clause.
    start_date : str
        Inclusive start date (YYYY-MM-DD).
    end_date : str
        Inclusive end date (YYYY-MM-DD).
    data_point : str or None
        Specific data_point value. If None, the condition is omitted.
    columns_str : str
        Comma-separated column names for the data columns (e.g. 'data0000,data0001,...').
        Must already be sanitised — this value is NOT parameterised because
        column names cannot be passed as psycopg2 parameters.

    Returns
    -------
    str
        SQL query string with %s placeholders for index_codes, start_date, end_date,
        and optionally data_point.
    """
    in_placeholders = ", ".join(["%s"] * len(index_codes))

    sql = f"""
        SELECT index_code,
               data_date,
               data_point,
               {columns_str}
          FROM {table_name}
         WHERE index_code IN ({in_placeholders})
           AND data_date >= %s
           AND data_date <= %s
    """

    if data_point is not None:
        sql += "      AND data_point = %s\n"

    sql += "      ORDER BY index_code, data_date"

    return sql


# ---------------------------------------------------------------------------
# Training queries
# ---------------------------------------------------------------------------

def query_training_results(model_id):
    """Query training results from biz_price_model_training.

    Returns: id, model_id, algorithm, accuracy (R² / MAPE), model_path,
             training_time, status, remark, create_time, update_time.
    """
    return """
        SELECT id,
               model_id,
               algorithm,
               accuracy,
               model_path,
               training_time,
               status,
               remark,
               create_time,
               update_time
          FROM psts_zj_new.biz_price_model_training
         WHERE model_id = %s
         ORDER BY algorithm, create_time DESC
    """


def query_training_detail(model_id, algorithm):
    """Query training detail (per-point results) from biz_price_model_training_detail.

    Returns: id, model_id, training_id, algorithm, data_date,
             data0000 through data2400 (96 columns of 15-minute interval values).
    """
    return """
        SELECT id,
               model_id,
               training_id,
               algorithm,
               data_date,
               data0000, data0015, data0030, data0045,
               data0100, data0115, data0130, data0145,
               data0200, data0215, data0230, data0245,
               data0300, data0315, data0330, data0345,
               data0400, data0415, data0430, data0445,
               data0500, data0515, data0530, data0545,
               data0600, data0615, data0630, data0645,
               data0700, data0715, data0730, data0745,
               data0800, data0815, data0830, data0845,
               data0900, data0915, data0930, data0945,
               data1000, data1015, data1030, data1045,
               data1100, data1115, data1130, data1145,
               data1200, data1215, data1230, data1245,
               data1300, data1315, data1330, data1345,
               data1400, data1415, data1430, data1445,
               data1500, data1515, data1530, data1545,
               data1600, data1615, data1630, data1645,
               data1700, data1715, data1730, data1745,
               data1800, data1815, data1830, data1845,
               data1900, data1915, data1930, data1945,
               data2000, data2015, data2030, data2045,
               data2100, data2115, data2130, data2145,
               data2200, data2215, data2230, data2245,
               data2300, data2315, data2330, data2345
          FROM psts_zj_new.biz_price_model_training_detail
         WHERE model_id = %s
           AND algorithm = %s
         ORDER BY data_date
    """


def query_algorithm_params(model_id):
    """Query algorithm parameters from biz_price_model_training_arithmetic.

    Returns: id, model_id, algorithm_type, param_name, param_value,
             param_range, is_active, create_time.
    """
    return """
        SELECT id,
               model_id,
               algorithm_type,
               param_name,
               param_value,
               param_range,
               is_active,
               create_time
          FROM psts_zj_new.biz_price_model_training_arithmetic
         WHERE model_id = %s
         ORDER BY algorithm_type, param_name
    """


def query_algorithm_template(algorithm_type):
    """Query algorithm template from biz_price_model_training_arithmetic_template.

    Returns: id, algorithm_type, param_name, default_value, param_range,
             param_description, is_required, create_time.
    """
    return """
        SELECT id,
               algorithm_type,
               param_name,
               default_value,
               param_range,
               param_description,
               is_required,
               create_time
          FROM psts_zj_new.biz_price_model_training_arithmetic_template
         WHERE algorithm_type = %s
         ORDER BY param_name
    """


# ---------------------------------------------------------------------------
# Threshold / seasonal / log queries
# ---------------------------------------------------------------------------

def query_threshold_rules(model_id):
    """Query price threshold rules from biz_price_model_training_arithmetic_threshold.

    Returns: id, model_id, time_period_start, time_period_end, min_price,
             max_price, is_active, create_time.
    """
    return """
        SELECT id,
               model_id,
               time_period_start,
               time_period_end,
               min_price,
               max_price,
               is_active,
               create_time
          FROM psts_zj_new.biz_price_model_training_arithmetic_threshold
         WHERE model_id = %s
         ORDER BY time_period_start
    """


def query_seasonal_config(model_id):
    """Query seasonal adjustment config from biz_price_model_training_arithmetic_season.

    Returns: id, model_id, season_type, adjustment_factor, start_month,
             end_month, is_active, create_time.
    """
    return """
        SELECT id,
               model_id,
               season_type,
               adjustment_factor,
               start_month,
               end_month,
               is_active,
               create_time
          FROM psts_zj_new.biz_price_model_training_arithmetic_season
         WHERE model_id = %s
         ORDER BY season_type, start_month
    """


def query_training_logs(model_id):
    """Query training logs from biz_price_model_training_log.

    Returns: id, model_id, training_id, log_level, message, create_time.
    """
    return """
        SELECT id,
               model_id,
               training_id,
               log_level,
               message,
               create_time
          FROM psts_zj_new.biz_price_model_training_log
         WHERE model_id = %s
         ORDER BY create_time
    """


def query_loss_curve(model_id, algorithm):
    """Query loss curve records from biz_price_model_training_loss_curve.

    Returns: id, model_id, training_id, algorithm, epoch, train_loss,
             val_loss, create_time.
    """
    return """
        SELECT id,
               model_id,
               training_id,
               algorithm,
               epoch,
               train_loss,
               val_loss,
               create_time
          FROM psts_zj_new.biz_price_model_training_loss_curve
         WHERE model_id = %s
           AND algorithm = %s
         ORDER BY epoch
    """


def query_correlation_heatmap(model_id):
    """Query correlation heatmap data from biz_price_model_analysis_coef.

    Returns: id, model_id, src_index_id_1, src_index_id_2, correlation_value,
             create_time.
    The id pairs reference ids in biz_price_model_src_index.
    """
    return """
        SELECT id,
               model_id,
               src_index_id_1,
               src_index_id_2,
               correlation_value,
               create_time
          FROM psts_zj_new.biz_price_model_analysis_coef
         WHERE model_id = %s
         ORDER BY src_index_id_1, src_index_id_2
    """


# ---------------------------------------------------------------------------
# Special dates (cross-schema)
# ---------------------------------------------------------------------------

def query_special_dates(start_date, end_date):
    """Query special dates (holidays) from biz_config_special_date in psts_zj_es schema.

    Returns: id, special_date, date_type, remark.
    """
    return """
        SELECT id,
               special_date,
               date_type,
               remark
          FROM psts_zj_es.biz_config_special_date
         WHERE special_date >= %s
           AND special_date <= %s
         ORDER BY special_date
    """


# ---------------------------------------------------------------------------
# Prediction queries
# ---------------------------------------------------------------------------

def query_prediction_results(model_id, start_date, end_date):
    """Query existing prediction results from biz_price_model_predict_daily_detail.

    Returns: id, model_id, predict_id, data_date,
             data0000 through data2400 (96 columns of 15-minute interval values),
             create_time.
    """
    return """
        SELECT id,
               model_id,
               predict_id,
               data_date,
               data0000, data0015, data0030, data0045,
               data0100, data0115, data0130, data0145,
               data0200, data0215, data0230, data0245,
               data0300, data0315, data0330, data0345,
               data0400, data0415, data0430, data0445,
               data0500, data0515, data0530, data0545,
               data0600, data0615, data0630, data0645,
               data0700, data0715, data0730, data0745,
               data0800, data0815, data0830, data0845,
               data0900, data0915, data0930, data0945,
               data1000, data1015, data1030, data1045,
               data1100, data1115, data1130, data1145,
               data1200, data1215, data1230, data1245,
               data1300, data1315, data1330, data1345,
               data1400, data1415, data1430, data1445,
               data1500, data1515, data1530, data1545,
               data1600, data1615, data1630, data1645,
               data1700, data1715, data1730, data1745,
               data1800, data1815, data1830, data1845,
               data1900, data1915, data1930, data1945,
               data2000, data2015, data2030, data2045,
               data2100, data2115, data2130, data2145,
               data2200, data2215, data2230, data2245,
               data2300, data2315, data2330, data2345,
               create_time
          FROM psts_zj_new.biz_price_model_predict_daily_detail
         WHERE model_id = %s
           AND data_date >= %s
           AND data_date <= %s
         ORDER BY data_date
    """


def query_prediction_daily_summary(model_id, start_date, end_date):
    """Query daily prediction summary from biz_price_model_predict_daily.

    Returns: id, model_id, data_date, avg_price, max_price, min_price,
             peak_time, valley_time, status, create_time.
    """
    return """
        SELECT id,
               model_id,
               data_date,
               avg_price,
               max_price,
               min_price,
               peak_time,
               valley_time,
               status,
               create_time
          FROM psts_zj_new.biz_price_model_predict_daily
         WHERE model_id = %s
           AND data_date >= %s
           AND data_date <= %s
         ORDER BY data_date
    """


def query_initial_prediction_detail(model_id, start_date, end_date):
    """Query initial prediction detail from biz_price_model_predict_daily_initial_detail.

    Returns: id, model_id, data_date, plus the 96 data columns and create_time.
    """
    return """
        SELECT id,
               model_id,
               data_date,
               data0000, data0015, data0030, data0045,
               data0100, data0115, data0130, data0145,
               data0200, data0215, data0230, data0245,
               data0300, data0315, data0330, data0345,
               data0400, data0415, data0430, data0445,
               data0500, data0515, data0530, data0545,
               data0600, data0615, data0630, data0645,
               data0700, data0715, data0730, data0745,
               data0800, data0815, data0830, data0845,
               data0900, data0915, data0930, data0945,
               data1000, data1015, data1030, data1045,
               data1100, data1115, data1130, data1145,
               data1200, data1215, data1230, data1245,
               data1300, data1315, data1330, data1345,
               data1400, data1415, data1430, data1445,
               data1500, data1515, data1530, data1545,
               data1600, data1615, data1630, data1645,
               data1700, data1715, data1730, data1745,
               data1800, data1815, data1830, data1845,
               data1900, data1915, data1930, data1945,
               data2000, data2015, data2030, data2045,
               data2100, data2115, data2130, data2145,
               data2200, data2215, data2230, data2245,
               data2300, data2315, data2330, data2345,
               create_time
          FROM psts_zj_new.biz_price_model_predict_daily_initial_detail
         WHERE model_id = %s
           AND data_date >= %s
           AND data_date <= %s
         ORDER BY data_date
    """


# ---------------------------------------------------------------------------
# Base parameter config
# ---------------------------------------------------------------------------

def query_base_params():
    """Query base parameter config from biz_price_model_training_arithmetic_base.

    Returns: id, param_name, param_value, param_description, create_time.
    """
    return """
        SELECT id,
               param_name,
               param_value,
               param_description,
               create_time
          FROM psts_zj_new.biz_price_model_training_arithmetic_base
         ORDER BY param_name
    """


# ---------------------------------------------------------------------------
# INSERT templates (for psycopg2 execute_values / executemany)
# ---------------------------------------------------------------------------

def insert_training_result(table_name):
    """Generate INSERT template for training results.

    Parameters
    ----------
    table_name : str
        Fully qualified table name, e.g. 'psts_zj_new.biz_price_model_training'.

    Returns
    -------
    str
        INSERT SQL with %s placeholders for (model_id, algorithm, accuracy,
        model_path, training_time, status, remark).
    """
    return f"""
        INSERT INTO {table_name}
                    (model_id, algorithm, accuracy, model_path,
                     training_time, status, remark)
             VALUES (%s, %s, %s, %s, %s, %s, %s)
    """


def insert_training_detail(table_name):
    """Generate INSERT template for training detail (per-point results).

    Parameters
    ----------
    table_name : str
        Fully qualified table name.

    Returns
    -------
    str
        INSERT SQL with %s placeholders for (model_id, training_id, algorithm,
        data_date, data0000, ..., data2345) — 100 parameters total.
    """
    columns = ", ".join([
        "data0000", "data0015", "data0030", "data0045",
        "data0100", "data0115", "data0130", "data0145",
        "data0200", "data0215", "data0230", "data0245",
        "data0300", "data0315", "data0330", "data0345",
        "data0400", "data0415", "data0430", "data0445",
        "data0500", "data0515", "data0530", "data0545",
        "data0600", "data0615", "data0630", "data0645",
        "data0700", "data0715", "data0730", "data0745",
        "data0800", "data0815", "data0830", "data0845",
        "data0900", "data0915", "data0930", "data0945",
        "data1000", "data1015", "data1030", "data1045",
        "data1100", "data1115", "data1130", "data1145",
        "data1200", "data1215", "data1230", "data1245",
        "data1300", "data1315", "data1330", "data1345",
        "data1400", "data1415", "data1430", "data1445",
        "data1500", "data1515", "data1530", "data1545",
        "data1600", "data1615", "data1630", "data1645",
        "data1700", "data1715", "data1730", "data1745",
        "data1800", "data1815", "data1830", "data1845",
        "data1900", "data1915", "data1930", "data1945",
        "data2000", "data2015", "data2030", "data2045",
        "data2100", "data2115", "data2130", "data2145",
        "data2200", "data2215", "data2230", "data2245",
        "data2300", "data2315", "data2330", "data2345",
    ])
    placeholders = ", ".join(["%s"] * 100)
    return f"""
        INSERT INTO {table_name}
                    (model_id, training_id, algorithm, data_date, {columns})
             VALUES (%s, %s, %s, %s, {placeholders})
    """


def insert_prediction_result(table_name):
    """Generate INSERT template for prediction results.

    Parameters
    ----------
    table_name : str
        Fully qualified table name.

    Returns
    -------
    str
        INSERT SQL with %s placeholders for (model_id, predict_id, data_date,
        data0000, ..., data2345) — 100 parameters total.
    """
    columns = ", ".join([
        "data0000", "data0015", "data0030", "data0045",
        "data0100", "data0115", "data0130", "data0145",
        "data0200", "data0215", "data0230", "data0245",
        "data0300", "data0315", "data0330", "data0345",
        "data0400", "data0415", "data0430", "data0445",
        "data0500", "data0515", "data0530", "data0545",
        "data0600", "data0615", "data0630", "data0645",
        "data0700", "data0715", "data0730", "data0745",
        "data0800", "data0815", "data0830", "data0845",
        "data0900", "data0915", "data0930", "data0945",
        "data1000", "data1015", "data1030", "data1045",
        "data1100", "data1115", "data1130", "data1145",
        "data1200", "data1215", "data1230", "data1245",
        "data1300", "data1315", "data1330", "data1345",
        "data1400", "data1415", "data1430", "data1445",
        "data1500", "data1515", "data1530", "data1545",
        "data1600", "data1615", "data1630", "data1645",
        "data1700", "data1715", "data1730", "data1745",
        "data1800", "data1815", "data1830", "data1845",
        "data1900", "data1915", "data1930", "data1945",
        "data2000", "data2015", "data2030", "data2045",
        "data2100", "data2115", "data2130", "data2145",
        "data2200", "data2215", "data2230", "data2245",
        "data2300", "data2315", "data2330", "data2345",
    ])
    placeholders = ", ".join(["%s"] * 100)
    return f"""
        INSERT INTO {table_name}
                    (model_id, predict_id, data_date, {columns})
             VALUES (%s, %s, %s, {placeholders})
    """


# ---------------------------------------------------------------------------
# DELETE templates
# ---------------------------------------------------------------------------

def delete_training_result(table_name):
    """Generate DELETE template for old training results by model_id.

    Parameters
    ----------
    table_name : str
        Fully qualified table name.

    Returns
    -------
    str
        DELETE SQL with a single %s placeholder for model_id.
    """
    return f"""
        DELETE FROM {table_name}
              WHERE model_id = %s
    """


def delete_prediction_result(table_name):
    """Generate DELETE template for old prediction results by model_id and date range.

    Parameters
    ----------
    table_name : str
        Fully qualified table name.

    Returns
    -------
    str
        DELETE SQL with %s placeholders for (model_id, start_date, end_date).
    """
    return f"""
        DELETE FROM {table_name}
              WHERE model_id = %s
                AND data_date >= %s
                AND data_date <= %s
    """

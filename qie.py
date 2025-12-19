import streamlit as st
import pickle
import pandas as pd

# 设置页面的标题、图标和布局
st.set_page_config(
    page_title="企鹅分类器",  # 页面标题
    page_icon=":penguin:",  # 页面图标
    layout="wide",
)

# 使用侧边栏实现多页面显示效果
with st.sidebar:
    # 增加文件存在判断，避免路径错误
    try:
        st.image('images/rigth_logo.png', width=100)
    except FileNotFoundError:
        st.warning("图片文件 images/rigth_logo.png 未找到")
    st.title('请选择页面')
    page = st.selectbox("请选择页面", ["简介页面", "预测分类页面"], label_visibility="collapsed")

if page == "简介页面":
    st.title("企鹅分类器:penguin:")
    st.header('数据集介绍')
    st.markdown('''"帕尔默群岛企鹅数据集是用于数据探索和数据可视化的一个出色的数据集，也可以作为机器学习入门练习。
该数据集是由Gorman等收集，并发布在一个名为palmerpenguins的R语言包，以对南极企鹅种类进行分类和研究。
该数据集记录了344行观测数据，包含3个不同物种的企鹅：阿德利企鹅、巴布亚企鹅和帽带企鹅的各项信息。"''')
    st.header('三种企鹅的卡通图像')
    # 增加文件存在判断
    try:
        st.image('images/penguins.png')
    except FileNotFoundError:
        st.warning("图片文件 images/penguins.png 未找到")

elif page == "预测分类页面":
    st.header("预测企鹅分类")
    st.markdown("这个Web应用是基于帕尔默群岛企鹅数据集构建的模型。只需输入6个信息，就可以预测企鹅的物种，使用下面的表单开始预测吧！")
    
    # 该页面是3:1:2的列布局
    col_form, col1, col_logo = st.columns([3, 1, 2])
    with col_form:
        # 运用表单和表单提交按钮
        with st.form('user_input'):
            island = st.selectbox('企鹅栖息的岛屿', options=['托尔斯森岛', '比斯科群岛', '德里马岛'])
            sex = st.selectbox('性别', options=['雄性', '雌性'])
            bill_length = st.number_input('喙的长度（毫米）', min_value=0.0)
            bill_depth = st.number_input('喙的深度（毫米）', min_value=0.0)
            flipper_length = st.number_input('翅膀的长度（毫米）', min_value=0.0)
            body_mass = st.number_input('身体质量（克）', min_value=0.0)
            submitted = st.form_submit_button('预测分类')
    
    # 初始化数据预处理格式中与岛屿相关的变量（缩进：属于预测分类页面）
    island_biscoe, island_dream, island_torgerson = 0, 0, 0
    # 根据用户输入的岛屿数据更改对应的值
    if island == '比斯科群岛':
        island_biscoe = 1
    elif island == '德里马岛':
        island_dream = 1
    elif island == '托尔斯森岛':
        island_torgerson = 1

    # 初始化数据预处理格式中与性别相关的变量（缩进：属于预测分类页面）
    sex_female, sex_male = 0, 0
    # 根据用户输入的性别数据更改对应的值
    if sex == '雌性':
        sex_female = 1
    elif sex == '雄性':
        sex_male = 1

    format_data = [bill_length, bill_depth, flipper_length, body_mass,
                   island_dream, island_torgerson, island_biscoe, sex_male, sex_female]

    # 加载模型和映射文件（增加异常处理）（缩进：属于预测分类页面）
    rfc_model = None
    output_uniques = None  # 统一变量名，避免混淆
    try:
        with open('rfc_model.pkl', 'rb') as f:
            rfc_model = pickle.load(f)
        with open('output_uniques.pkl', 'rb') as f:
            output_uniques = pickle.load(f)  # 加载的是 Index 对象
    except FileNotFoundError:
        st.error("模型文件 rfc_model.pkl 或 output_uniques.pkl 未找到，请检查路径！")
    except Exception as e:
        st.error(f"加载模型失败：{str(e)}")

    # 预测逻辑（修复判断条件）（缩进：属于预测分类页面）
    if submitted and rfc_model is not None and not output_uniques.empty:  # 关键修复
        try:
            # 1. 构造独热编码（严格对齐训练时的特征顺序）
            train_features = rfc_model.feature_names_in_
            feature_dict = {col: 0 for col in train_features}
            
            # 填充数值特征
            feature_dict['喙的长度'] = bill_length
            feature_dict['喙的深度'] = bill_depth
            feature_dict['翅膀的长度'] = flipper_length
            feature_dict['身体质量'] = body_mass
            
            # 填充岛屿的独热编码
            island_col = f'企鹅栖息的岛屿_{island}'
            if island_col in feature_dict:
                feature_dict[island_col] = 1
            
            # 填充性别的独热编码
            sex_col = f'性别_{sex}'
            if sex_col in feature_dict:
                feature_dict[sex_col] = 1

            # 2. 转换为模型需要的格式
            format_data = [feature_dict[col] for col in train_features]
            format_df = pd.DataFrame([format_data], columns=train_features)

            # 3. 预测
            predict_code = rfc_model.predict(format_df)[0]
            predict_species = output_uniques[predict_code]

            # 显示结果
            st.success(f'根据您输入的数据，预测该企鹅的物种名称是：**{predict_species}**')

            # 显示图片
            with col_logo:
                try:
                    st.image(f'images/{predict_species}.png', width=300)
                except FileNotFoundError:
                    st.warning(f"未找到 {predict_species} 对应的图片文件")

        except Exception as e:
            st.error(f"预测失败：{str(e)}")
    else:
        with col_logo:
            if not submitted:
                st.info("请填写表单并点击“预测分类”按钮")
            else:
                st.warning("模型或映射数据加载失败，无法预测！")

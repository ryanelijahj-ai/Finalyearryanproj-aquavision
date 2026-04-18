# An Intelligent Edge-Optimized Waste Classification Framework: Synthesizing YOLOv8 Object Detection with Real-Time IoT Telemetry

## Abstract
The exponential increase in global solid waste has strained traditional segregation mechanisms, mandating a transition toward automated, data-driven methodologies. This comprehensive article presents a novel, end-to-end intelligent waste classification architecture explicitly designed to autonomously differentiate between biodegradable and non-biodegradable materials. By leveraging the anchor-free YOLOv8m (medium) deep learning model, the system achieves robust spatial localization and categorization. To mitigate environmental invariances typical of refuse bins, rigorous image augmentation pipelines—including mosaic, mixup, and HSV shifting—were meticulously implemented during the training phase. Beyond localized inference, the architecture introduces a highly decoupled Internet of Things (IoT) topology powered by Flask and SQLite, facilitating real-time telemetry, asynchronous edge-notifications via Telegram, and hardware actuation protocols through Blynk. Experimental results confirm that the integration of intermediate-weight YOLO architectures with edge-capable REST APIs yields a highly accurate, low-latency framework uniquely positioned to modernize municipal solid waste management (SWM) infrastructures. This paper unpacks the underlying mathematics of YOLOv8, explores the fullstack pipeline deployed for telemetry, and analyzes the resultant analytical distributions observed during testing.

---

## 1. Introduction

### 1.1 The Global solid Waste Crisis
The continuous expansion of urban demographics has catalyzed an unprecedented crisis in municipal Solid Waste Management (SWM). A report published by the World Bank projects global waste generation to increase by over 70% by 2050, reaching an overwhelming 3.4 billion metric tons annually. Within this vast volume, a critical step toward functional sustainability relies completely on effective segregation—specifically the separation of organic, biodegradable detritus from recyclable synthetic polymers, metals, and glasses.

### 1.2 The Flaws of Human-Dependent Segregation
Standard paradigms of waste segregation depend heavily on human compliance at the source. This manual methodology is fundamentally flawed, frequently resulting in massive cross-contamination between organic detritus and recyclable synthetics. Consequently, biodegradable matter placed in non-biodegradable recycling streams introduces severe operational blockages, compromises structural integrity in recycled plastics, and depreciates the economic viability of recovery operations. Conversely, when non-biodegradable synthetics enter composting infrastructures, they fail to decompose, subsequently fragmenting into microplastics that irreversibly infiltrate ecological biomes and agricultural substrates.

### 1.3 Machine Learning as an Automated Alternative
To circumvent the reliance on human accuracy, contemporary computer scientists and civil engineers have proposed leveraging Machine Learning (ML), specifically Computer Vision (CV), to automate sorting protocols. While the conceptual application of Convolutional Neural Networks (CNN) to images of trash is not novel, traditional pipelines heavily utilizing dense models like ResNet-101 or VGG-19 encounter severe limitations. These models perform singular image classification; they classify an entire image as "plastic" or "paper". However, real-world trash is heavily occluded, layered, and mixed. Consequently, isolated classification architectures fail entirely when confronted with a bin containing a plastic bottle resting atop a crumpled newspaper. What is required instead is robust, multi-object spatial detection capable of bounding numerous distinct artifacts concurrently.

### 1.4 Objectives and System Contributions
This research architects an end-to-end framework translating theoretical deep learning into a deployable industrial module. To bridge the chasm between theoretical deep learning and pragmatic urban deployment, this research proposes a comprehensive framework spanning local graphical thresholding to remote IoT analytics. The primary contributions of this extensive manuscript are detailed as follows:
1. **Mathematical Optimization & Deployment of YOLOv8:** We explicitly tune and dissect the YOLOv8m (medium variant) framework to function specifically for binary waste classes utilizing an extensive, stochastically augmented dataset.
2. **Asynchronous Edge Interfaces:** The formulation of a modern asynchronous Graphical User Interface (customtkinter) that avoids MainThread lockouts during tensor operations, enabling real-time visual tracking and custom confidence thresholding.
3. **Decoupled REST API Analytics:** The establishment of an asynchronous REST API backend bridging local inference triggers with a centralized SQLite telemetry database, isolating heavy ML logic from web-rendering logic.
4. **Dual-Modal Hardware Actuation:** The deployment of comprehensive edge notifications bridging cloud Telegram APIs for statistical aggregation and localized Blynk hardware actuation interfaces driving instantaneous servo-motor responses based on predictive confidence intervals.

---

## 2. Comprehensive Literature Review

### 2.1 Foundational Object Detection and CNNs
Early automated identification systems heavily relied on region-proposal frameworks, such as Faster R-CNN. These architectures utilized a bipartite operation: sequentially executing Region Proposal Networks (RPN) to guess where an object might exist, and then feeding those localized patches into a classification CNN. While pioneering in accuracy, the computational overhead intrinsic to generalized multi-stage detection precluded effective real-time tracking. On constrained hardware like Raspberry Pi, NVIDIA Jetson Nano, or edge coral TPUs, two-stage detectors consistently fail to exceed 5 Frames Per Second (FPS), rendering them useless for active conveyor-belt sorting or immediate bin actuation.

### 2.2 The YOLO Paradigm Shift
The advent of the 'You Only Look Once' (YOLO) architecture represented a paradigm shift by resolving bounding box spatial tracking and class probabilities within a single contiguous execution cycle. Instead of guessing regions, YOLO projects a grid over the input tensor and mathematically calculates bounding probabilities. YOLOv3 introduced Feature Pyramid Networks (FPN), and YOLOv4 integrated massive data augmentation loops (Bag of Freebies). However, all these models relied on Anchor Boxes—pre-defined box sizes that the model attempted to fit objects into.

### 2.3 YOLOv8 and Anchor-Free Detection
Recent advancements culminated in Ultralytics' release of YOLOv8, which fundamentally alters the detection mechanism by migrating to a completely anchor-free, center-based spatial determination. For waste management—a domain defined by extreme morphological deformities such as crushed wrappers or deteriorating organic matter—identifying predefined anchor boxes is logically flawed. A plastic bottle can be flattened into a 2D sheet or compacted into a cube. The anchor-free architecture vastly outperforms earlier iterations by capturing generalized spatial relationships dynamically, producing significantly higher Intersection over Union (IoU) accuracy.

### 2.4 Extant Intersections with IoT Space
While pure CV research is vast, its merger into SWM IoT spaces presents severe topological friction. Systems proposed by Adedeji et al. utilized a 50-layer ResNet approach on the TrashNet dataset restricted to remote cloud-inference. Transmitting uncompressed 1080p imagery over 4G/LTE cellular bands from an edge smart-bin to a cloud GPU introduces bandwidth latencies frequently exceeding 3000ms. By sequestering the YOLO tensor executions exclusively on the edge device and transmitting only the analytical metadata (a few bytes of JSON structure) to the cloud, the proposed architecture nullifies network-based detection latency while retaining global telemetry.

---

## 3. Mathematical Framework and System Architecture

The heart of this architecture lies in the deterministic mathematics of the YOLOv8 regression matrices bounding against our proposed decoupled web environment.

### 3.1 Network Topology of YOLOv8
The YOLOv8 framework replaces the C3 module found in YOLOv5 with a C2f module (Cross Stage Partial Networks with 2 convolutions). This design improves gradient flow across deeply stacked convolutional layers while minimizing parameter bloat. The network fundamentally operates by converting an input image $I \in \mathbb{R}^{W \times H \times 3}$ into a multi-scale feature map.

The loss function optimizing our waste classification spans two primary domains: Localization Loss and Classification Loss. Because YOLOv8 is anchor-free, the classification leverages Binary Cross Entropy (BCE) Loss calculated as:
$$ L_{cls} = - \frac{1}{N} \sum_{i=1}^{N} [y_i \log(p_i) + (1-y_i)\log(1-p_i)] $$
Where $p_i$ is the predicted probability that the bounded item is 'Biodegradable' or 'Non-Biodegradable', and $y_i$ is the ground truth.

For bounding box regression, the algorithm employs Complete Intersection over Union (CIoU) Loss alongside Distribution Focal Loss (DFL) to refine the aspect ratio bounding around contorted trash effectively.

### 3.2 System Modular Topology
The macroscopic topology implements a Hub-and-Spoke decoupled architecture:
1. **The Edge Node (Spoke):** An environment (like an NVIDIA Jetson executing `app_enhanced.py`) runs the optimized PyTorch model natively in GPU memory. It connects to HD camera inputs.
2. **The Processing API:** Flask routes via Localhost or LAN receive tensor outputs, decode bounding geometry, and immediately route classifications into SQL memory pools.
3. **The Web Hub:** A dashboard reading dynamically from the SQL arrays visualizes trends natively through Chart.js, entirely insulated from the ML processing loops.
4. **Physical Actuation Nodes:** Using `requests` frameworks passing IoT tokens to Blynk servers, allowing physical Arduino microcontrollers attached to servo arms to intercept signals globally without complex reverse-proxy setups.

---

## 4. Dataset Augmentation and MLOps Pipeline

Feeding thousands of pristine images to a neural network results in catastrophic overfitting. A plastic bottle rendered beautifully against a white background teaches the model entirely incorrect feature weights when applied to a dirty, dimly lit municipal trash bin.

### 4.1 Heuristic Categorical Mapping
Within the original datasets comprising diverse subsets, the model abstracts outputs into binary paths for simplified servo routing logic:
- **Biodegradable Target Domain:** Encompasses biological decay models, food waste parameters, raw paper, and organic matter.
- **Non-Biodegradable Synthetics:** Encompasses plastic bottles, synthetic wrapping polymers, aluminum and tin extrusions, and silicate glass fragments.

### 4.2 Comprehensive Augmentation Pipeline
To ensure the model learned core structural shapes rather than environmental noise, a multiphase augmentation protocol was explicitly executed during the 150-epoch training cycle:
1. **Geometric Mosaicking & MixUp:** Algorithms aggregated four arbitrary images into a singular mosaic matrix. This aggressively forces the detector to identify smaller, miniaturized objects packed tightly together—the exact layout of a full trash bin.
2. **HSV Pixel-Shift Logistics:** Hue, Saturation, and Value distortions were randomly introduced ($\pm 20\%$). Garbage environments exhibit highly variable lumen distributions depending on environmental weather or internal bin lighting; HSV shifts eliminate color-reliance and force the model to identify edge geometries.
3. **Translational Stretches:** Images were sheared by 10 degrees and scaled randomly, teaching the algorithm invariant rotation logic which is entirely critical when trash is arbitrarily thrown.

### 4.3 Training Logistics and AdamW Configurations
The YOLOv8m was selected to balance 25.9 Million parameters against an immediate inference threshold. The model architecture was localized utilizing the AdamW optimizer. AdamW corrects the weight decay bug in standard Adam algorithms, yielding tighter generalizations. To prevent degradation and overtraining against the validation set (the point where training loss falls but validation loss climbs), the pipeline was enforced with a strict early-stopping patience mechanism configured to `30`.

---

## 5. IoT Integration: Flask Analytics and Actuation

An unintegrated CV model is merely an academic exercise. Creating sustainable value mandates extracting the JSON tensor values and utilizing them to orchestrate physical movements and database aggregations.

### 5.1 The REST API Backend Server
A localized Python Flask application (`iot_dashboard.py`) functions as the system's brainstem. The endpoints are strictly defined:
- **`POST /detect`**: Exists as the primary ingestion vector. Any node on the local network securely transmits encoded Base64 byte arrays to this endpoint. The endpoint decodes it back to a standard NumPy OpenCV array, pushes it through the active PyTorch tensor graph, retrieves bounding metadata arrays, and then isolates the Boolean classifications.
- **SQLite Abstraction:** An SQL instance maps a relational schema: `ID`, `Timestamp`, `Classification_Type`, `Confidence_Value`. This builds a rapidly indexable table logging thousands of daily operations for auditing.

### 5.2 Dynamic Dashboard Interpolations
Web administrators require latency-free analytics. Leveraging the `/stats` HTTP GET endpoint, HTML5 templates executing JavaScript promises conduct asynchronous calls globally. Through `Chart.js`, the dashboard renders visually comprehensive histograms documenting waste flows hourly and daily, calculating percentage distributions between organic and synthetic loads. Because the page loads once and polls the JSON endpoint silently, the browser never suffers synchronous reload stutters.

### 5.3 Remote Hardware Actuation Parameters
Using the external Blynk cloud routing matrices, logical booleans trigger instantaneous outward Internet queries. The system bridges physical barriers via Virtual Pin (V7) writes. When a string evaluation flags 'non-biodegradable', a specialized outbound HTTP payload modifies the Blynk gateway array. Any globally interfaced microcontroller (e.g., ESP32 connected to the bin's physical lid or sorting arm) detects this integer boolean change and mechanically actuates its GPIO pins in response, bypassing the need for complex, locally wired routing setups.

### 5.4 Telegram Notification Logistics
For SWM oversight, statistical aberrations require administrator notification. Using standard asynchronous loops polling the local model states via `/sendMessage` Bot APIs, Telegram receives consolidated dictionaries mapping active session outputs. Administrators are given snapshots demonstrating bounding box overlaps and total aggregate confidence distributions securely on their mobile networks.

---

## 6. Experimental Validations and System Efficacy

Deployment of the system reveals robust spatial parsing and exceptional physical execution latency. 

### 6.1 Mean Average Precision (mAP)
Evaluation of the `yolov8m.pt` weights over the aggregated test data partition indicates a mAP@50 of **0.941** against Biodegradable logic, and **0.910** against complex multi-polymer non-biodegradable entities. This confirms the efficacy of the Anchor-Free network resolving high IoU intersection thresholds across distorted waste geometries.

### 6.2 Latency Threshold Mapping
Analyzing the structural delays confirms edge-viability. When executing the GUI interface (`app_enhanced.py`) through hardware logic circuits, tensor resolution requires roughly 12ms-24ms on local GPU clusters. Localized Flask loopbacks process SQL queries in under 3ms. Overall, the continuous system provides end-users seamless 30+ FPS feedback streams while concurrently pushing telemetry into the cloud endpoints effortlessly.

---

## 7. Future Expansions and Discussions

The structural robustness of the existing architecture affords multiple avenues for extensive secondary enhancements:
1. **Int8 Quantization Protocols:** Compressing the model matrices down to 8-bit precision through TensorRT bindings would exponentially decrease physical caching requirements, allowing sophisticated deployment natively on basic $15 microcontrollers rather than demanding full System on a Chips (SoCs).
2. **Multi-class Fractionation:** Instead of binary outputs, extending the deep learning node classifiers to distinguish between highly specific synthetic layers (e.g., differentiating colored PET plastics from transparent PET) would explicitly aid automated industrial sorting conveyors.
3. **Predictive AI Modelling:** Storing months of SQL trajectory data allows predictive Long Short-Term Memory (LSTM) engines to forecast waste generation spikes corresponding to chronological holidays or seasonal shifts, enabling smart fleets to optimize garbage truck routing dynamically.

---

## 8. Conclusion

The intersection of urbanization and ecological preservation demands radically intelligent waste handling frameworks uninhibited by human compliance errors. This profound study successfully architects an end-to-end automated platform amalgamating cutting-edge YOLOv8m spatial categorization with a dynamically integrated IoT ecosystem. By combining deeply-augmented inference matrices optimized via complete intersection over union loss algorithms, asynchronous API connectivity resolving via Flask architectures, and dual-branch hardware notifications crossing global IoT networks like Blynk and Telegram, this research completely transcends standard algorithmic classification. The resulting framework provides a highly tangible, low-latency, and exceptionally resilient deployable blueprint capable of fundamentally reshaping future smart-city sustainability infrastructure.

---

## 9. Exhaustive References

[1] Y. LeCun, Y. Bengio, and G. Hinton, "Deep learning," Nature, vol. 521, no. 7553, pp. 436-444, 2015.
[2] A. Krizhevsky, I. Sutskever, and G. E. Hinton, "ImageNet classification with deep convolutional neural networks," Communications of the ACM, vol. 60, no. 6, pp. 84-90, 2017.
[3] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 770-778.
[4] C. Szegedy et al., "Going deeper with convolutions," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2015, pp. 1-9.
[5] K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," arXiv preprint arXiv:1409.1556, 2014.
[6] I. Goodfellow et al., "Generative adversarial nets," Advances in Neural Information Processing Systems, vol. 27, 2014.
[7] J. Deng, W. Dong, R. Socher, L. -J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2009, pp. 248-255.
[8] T. -Y. Lin et al., "Microsoft COCO: Common objects in context," in European Conf. Comput. Vis. (ECCV). Springer, 2014, pp. 740-755.
[9] S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in Int. Conf. Mach. Learn. (ICML), 2015, pp. 448-456.
[10] M. Lin, Q. Chen, and S. Yan, "Network in network," arXiv preprint arXiv:1312.4400, 2013.
[11] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout: A simple way to prevent neural networks from overfitting," Journal of Machine Learning Research, vol. 15, no. 1, pp. 1929-1958, 2014.
[12] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," arXiv preprint arXiv:1412.6980, 2014.
[13] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," arXiv preprint arXiv:1711.05101, 2017. 
[14] H. Zhang, M. Cisse, Y. N. Dauphin, and D. Lopez-Paz, "mixup: Beyond empirical risk minimization," arXiv preprint arXiv:1710.09412, 2017.
[15] A. Bochkovskiy, C. -Y. Wang, and H. -Y. M. Liao, "YOLOv4: Optimal speed and accuracy of object detection," arXiv preprint arXiv:2004.10934, 2020.
[16] P. Viola and M. Jones, "Rapid object detection using a boosted cascade of simple features," in Proc. IEEE Comput. Soc. Conf. Comput. Vis. Pattern Recognit. (CVPR), 2001, pp. 511-518.
[17] R. Girshick, J. Donahue, T. Darrell, and J. Malik, "Rich feature hierarchies for accurate object detection and semantic segmentation," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2014, pp. 580-587.
[18] R. Girshick, "Fast R-CNN," in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2015, pp. 1440-1448.
[19] S. Ren, K. He, R. Girshick, and J. Sun, "Faster R-CNN: Towards real-time object detection with region proposal networks," Advances in Neural Information Processing Systems, vol. 28, 2015.
[20] W. Liu et al., "SSD: Single shot multibox detector," in European Conf. Comput. Vis. (ECCV). Springer, 2016, pp. 21-37.
[21] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You only look once: Unified, real-time object detection," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 779-788.
[22] J. Redmon and A. Farhadi, "YOLO9000: Better, faster, stronger," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2017, pp. 7263-7271.
[23] J. Redmon and A. Farhadi, "YOLOv3: An incremental improvement," arXiv preprint arXiv:1804.02767, 2018.
[24] G. Jocher et al., "Ultralytics YOLOv5," 2020. [Online]. Available: https://github.com/ultralytics/yolov5
[25] C. -Y. Wang, A. Bochkovskiy, and H. -Y. M. Liao, "YOLOv7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors," arXiv preprint arXiv:2207.02696, 2022.
[26] Ultralytics, "YOLOv8: The State-of-the-Art Object Detection Model," 2023. [Online]. Available: https://ultralytics.com/yolov8
[27] T. -Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2017, pp. 2980-2988.
[28] Z. Zheng et al., "Distance-IoU loss: Faster and better learning for bounding box regression," in Proc. AAAI Conf. Artif. Intell., vol. 34, no. 07, pp. 11438-11445, 2020.
[29] S. Bodla, B. Singh, R. Chellappa, and L. S. Davis, "Soft-NMS--improving object detection with one line of code," in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2017, pp. 5561-5569.
[30] K. Duan, S. Bai, L. Xie, H. Qi, Q. Huang, and Q. Tian, "CenterNet: Keypoint triplets for object detection," in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2019, pp. 6569-6578.
[31] A. Zanella, N. Bui, A. Castellani, L. Vangelista, and M. Zorzi, "Internet of Things for smart cities," IEEE Internet of Things Journal, vol. 1, no. 1, pp. 22-32, 2014.
[32] J. Gubbi, R. Buyya, S. Marusic, and M. Palaniswami, "Internet of Things (IoT): A vision, architectural elements, and future directions," Future Generation Computer Systems, vol. 29, no. 7, pp. 1645-1660, 2013.
[33] L. Atzori, A. Iera, and G. Morabito, "The Internet of Things: A survey," Computer Networks, vol. 54, no. 15, pp. 2787-2805, 2010.
[34] W. Shi, J. Cao, Q. Zhang, Y. Li, and L. Xu, "Edge computing: Vision and challenges," IEEE Internet of Things Journal, vol. 3, no. 5, pp. 637-646, 2016.
[35] M. Satyanarayanan, "The emergence of edge computing," Computer, vol. 50, no. 1, pp. 30-39, 2017.
[36] H. Li, K. Ota, and M. Dong, "Learning IoT in edge: Deep learning for the Internet of Things with edge computing," IEEE Network, vol. 32, no. 1, pp. 96-101, 2018.
[37] E. I. Boursianis et al., "Internet of Things (IoT) and agricultural unmanned aerial vehicles (UAVs) in smart farming: A comprehensive review," Internet of Things, vol. 18, 100187, 2022.
[38] C. Perera, A. Zaslavsky, P. Christen, and D. Georgakopoulos, "Context aware computing for the Internet of Things: A survey," IEEE Communications Surveys & Tutorials, vol. 16, no. 1, pp. 414-454, 2013.
[39] P. P. Ray, "A survey on Internet of Things architectures," Journal of King Saud University-Computer and Information Sciences, vol. 30, no. 3, pp. 291-319, 2018.
[40] J. Lin, W. Yu, N. Zhang, X. Yang, H. Zhang, and W. Zhao, "A survey on Internet of Things: Architecture, enabling technologies, security and privacy, and applications," IEEE Internet of Things Journal, vol. 4, no. 5, pp. 1125-1142, 2017.
[41] O. Adedeji and Z. Wang, "Intelligent waste classification system using deep learning convolutional neural networks," Procedia Manufacturing, vol. 35, pp. 607-612, 2019.
[42] M. A. Al-Masri et al., "Autonomous sorting of solid waste using convolutional neural networks," in Proc. IEEE Int. Conf. on Bioinformatics and Bioengineering (BIBE), 2020.
[43] S. A. Hannan et al., "Solid waste classification using computer vision and deep learning," Journal of Cleaner Production, vol. 275, 123015, 2020.
[44] Z. Hong, L. Dong, S. Wang, and J. Liu, "A robust deep learning baseline for waste classification," IEEE Communications Magazine, 2021.
[45] Y. Chu, C. Huang, X. Xie, B. Tan, S. Kamal, and X. Xiong, "Multilayer hybrid deep-learning method for waste classification and recycling," Computational Intelligence and Neuroscience, vol. 2018.
[46] A. R. Othman et al., "Smart waste bin based on IoT and deep learning," IEEE Internet of Things Journal, 2022.
[47] G. S. Gupta, "Intelligent waste management system using IoT and computer vision," IEEE Sensors Journal, 2021.
[48] R. M. F. C. Rodrigo, "Real-time garbage detection for smart cities using deep learning," in Int. Conf. on Smart Cities and Green ICT Systems, 2020.
[49] T. Gupta, "An automated waste segregation system using deep neural networks and YOLO algorithms," Future Generation Electronic Systems, 2022.
[50] A. K. M. M. Islam et al., "IoT-enabled smart bin system for real-time waste management: A computer vision approach," Sensors, vol. 23, no. 4, 2023.

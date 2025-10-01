import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox, ttk, colorchooser, Toplevel, Scale, Button, Label, HORIZONTAL, DoubleVar, IntVar, Entry
from PIL import Image, ImageTk, ImageEnhance, ImageFilter, ImageDraw, ImageFont, ImageOps
import numpy as np
import threading
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import sv_ttk # Import sv_ttk for a modern theme

class ImageProcessor:
    @staticmethod
    def apply_effect(image, effect, factor):
        if effect == "Grayscale": return image.convert("L").convert("RGB")
        if effect == "Blur": return image.filter(ImageFilter.GaussianBlur(radius=factor))
        if effect == "Brightness": return ImageEnhance.Brightness(image).enhance(factor)
        if effect == "Contrast": return ImageEnhance.Contrast(image).enhance(factor)
        if effect == "Sharpen": return ImageEnhance.Sharpness(image).enhance(factor)
        return image
    @staticmethod
    def apply_sepia(image):
        if image.mode != 'RGB': image = image.convert('RGB')
        sepia_matrix = (0.393, 0.769, 0.189, 0, 0.349, 0.686, 0.168, 0, 0.272, 0.534, 0.131, 0)
        return image.convert('RGB', sepia_matrix)
    @staticmethod
    def apply_vignette(image):
        width, height = image.size; gradient = Image.new('L', (width, height), 255); draw = ImageDraw.Draw(gradient)
        radius_x, radius_y = width * 0.8, height * 0.8
        for i in range(255):
            alpha = 255 - i; draw.ellipse((width/2-(radius_x*i/255), height/2-(radius_y*i/255), width/2+(radius_x*i/255), height/2+(radius_y*i/255)), fill=alpha)
        image_alpha = image.copy()
        if image_alpha.mode != 'RGBA': image_alpha = image_alpha.convert('RGBA')
        image_alpha.putalpha(gradient); background = Image.new('RGBA', (width, height), (0,0,0,255)); background.paste(image_alpha, (0,0), image_alpha); return background.convert('RGB')
    @staticmethod
    def apply_solarize(image, threshold=128): return ImageOps.solarize(image, threshold=threshold)
    @staticmethod
    def apply_invert(image): return ImageOps.invert(image.convert('RGB'))
    @staticmethod
    def apply_emboss(image): return image.filter(ImageFilter.EMBOSS)
    @staticmethod
    def apply_edge_enhance(image): return image.filter(ImageFilter.EDGE_ENHANCE)
    @staticmethod
    def apply_find_edges(image): return image.filter(ImageFilter.FIND_EDGES)
    @staticmethod
    def apply_posterize(image, bits=4): return ImageOps.posterize(image.convert('RGB'), bits)
    @staticmethod
    def apply_contour(image): return image.filter(ImageFilter.CONTOUR)
    @staticmethod
    def apply_detail(image): return image.filter(ImageFilter.DETAIL)
    @staticmethod
    def apply_smooth(image): return image.filter(ImageFilter.SMOOTH)
    @staticmethod
    def apply_unsharp_mask(image, radius, percent, threshold): return image.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))
    @staticmethod
    def apply_quantize(image, colors): return image.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    @staticmethod
    def rotate(image, angle): return image.rotate(angle, expand=True)
    @staticmethod
    def flip(image, direction):
        if direction == 'h': return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        elif direction == 'v': return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        return image
    @staticmethod
    def resize(image, factor):
        new_width, new_height = int(image.width * factor), int(image.height * factor)
        return image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    @staticmethod
    def crop(image, box): return image.crop(box)
    @staticmethod
    def apply_color_balance(image, adjustments):
        img_array = np.array(image, dtype=np.float32)
        s_adj, m_adj, h_adj = adjustments['shadows'], adjustments['midtones'], adjustments['highlights']
        luminosity = (0.299*img_array[:,:,0] + 0.587*img_array[:,:,1] + 0.114*img_array[:,:,2])
        shadow_mask, midtone_mask, highlight_mask = luminosity<85, (luminosity>=85)&(luminosity<170), luminosity>=170
        for mask, (r,g,b) in zip([shadow_mask, midtone_mask, highlight_mask], [s_adj, m_adj, h_adj]):
            img_array[mask,0]+=r; img_array[mask,1]+=g; img_array[mask,2]+=b
        return Image.fromarray(np.clip(img_array, 0, 255).astype(np.uint8))
    
    @staticmethod
    def apply_curves(image, points, channel='RGB'):
        if not points or len(points) < 2: return image
        lut = ImageProcessor.create_curves_lut(points)
        
        if image.mode == 'L':  # Grayscale
            return image.point(lut)
        elif image.mode == 'RGB':
            if channel == 'RGB':
                # Apply the same LUT to all three channels by flattening it
                flat_lut = np.stack([lut, lut, lut]).flatten()
                return image.point(flat_lut)
            else:  # Specific channel
                img_copy = image.copy().convert('RGB')
                channels = list(img_copy.split())
                if channel == 'R':
                    channels[0] = channels[0].point(lut)
                elif channel == 'G':
                    channels[1] = channels[1].point(lut)
                elif channel == 'B':
                    channels[2] = channels[2].point(lut)
                return Image.merge('RGB', channels)
        return image
    
    @staticmethod
    def create_curves_lut(points):
        x_points = [p[0] for p in points]; y_points = [p[1] for p in points]
        x_interp = np.linspace(0, 255, 256); y_interp = np.interp(x_interp, x_points, y_points)
        return np.clip(y_interp, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_text(image, text, position, font_path, font_size, color):
        img_copy = image.copy().convert('RGBA')
        draw = ImageDraw.Draw(img_copy)
        try: font = ImageFont.truetype(font_path, font_size)
        except IOError: font = ImageFont.load_default()
        
        text_bbox = draw.textbbox(position, text, font=font)
        bg_rect = [text_bbox[0] - 5, text_bbox[1] - 5, text_bbox[2] + 5, text_bbox[3] + 5]
        draw.rectangle(bg_rect, fill=(0, 0, 0, 128))
        
        draw.text(position, text, font=font, fill=color)
        return img_copy.convert('RGB')

    @staticmethod
    def equalize_histogram(image):
        return ImageOps.equalize(image.convert('RGB'))

class CurveEditor(tk.Frame):
    def __init__(self, parent, image, on_update, on_apply):
        super().__init__(parent)
        self.parent = parent
        self.image = image
        self.on_update = on_update
        self.on_apply = on_apply
        self.points = [(0, 0), (255, 255)]
        self.active_point = None
        
        # Use a new figure to avoid conflicts
        self.fig = Figure(figsize=(4, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True)

        self.draw_curve()

        self.canvas_widget.bind("<ButtonPress-1>", self.on_press)
        self.canvas_widget.bind("<B1-Motion>", self.on_drag)
        self.canvas_widget.bind("<ButtonRelease-1>", self.on_release)

        btn_frame = ttk.Frame(self)
        btn_frame.pack(pady=10)
        ttk.Button(btn_frame, text="Apply", command=self.apply_and_close).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Cancel", command=parent.destroy).pack(side=tk.LEFT, padx=5)
        
        self.pack(fill=tk.BOTH, expand=True)
        self.update_live_preview()

    def draw_curve(self):
        self.ax.clear()
        
        x_points = [p[0] for p in self.points]
        y_points = [p[1] for p in self.points]
        
        x_smooth = np.linspace(0, 255, 256)
        y_smooth = np.interp(x_smooth, x_points, y_points)
        self.ax.plot(x_smooth, y_smooth, 'r-')
        
        self.ax.plot(x_points, y_points, 'ro')

        self.ax.set_xlim(0, 255)
        self.ax.set_ylim(0, 255)
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.grid(True)
        self.ax.set_xlabel("Input Tone"); self.ax.set_ylabel("Output Tone")
        self.fig.tight_layout()
        self.canvas.draw()
    
    def on_press(self, event):
        x, y = self.canvas_widget.winfo_pointerx() - self.canvas_widget.winfo_rootx(), self.canvas_widget.winfo_pointery() - self.canvas_widget.winfo_rooty()
        display_coords = self.ax.transData.inverted().transform((x, y))
        
        if 0 <= display_coords[0] <= 255 and 0 <= display_coords[1] <= 255:
            min_dist = float('inf')
            closest_point_index = -1
            for i, p in enumerate(self.points):
                dist = np.sqrt((p[0] - display_coords[0])**2 + (p[1] - display_coords[1])**2)
                if dist < min_dist:
                    min_dist = dist
                    closest_point_index = i
            
            if min_dist < 20:
                self.active_point = closest_point_index
            else:
                self.points.append(tuple(display_coords))
                self.points.sort(key=lambda p: p[0])
                self.active_point = self.points.index(tuple(display_coords))
            self.draw_curve()
            self.update_live_preview()

    def on_drag(self, event):
        if self.active_point is not None:
            x, y = self.canvas_widget.winfo_pointerx() - self.canvas_widget.winfo_rootx(), self.canvas_widget.winfo_pointery() - self.canvas_widget.winfo_rooty()
            data_x, data_y = self.ax.transData.inverted().transform((x, y))
            
            if self.active_point == 0:
                data_x, data_y = 0, np.clip(data_y, 0, 255)
            elif self.active_point == len(self.points) - 1:
                data_x, data_y = 255, np.clip(data_y, 0, 255)
            else:
                data_x, data_y = np.clip(data_x, 0, 255), np.clip(data_y, 0, 255)
            
            self.points[self.active_point] = (data_x, data_y)
            self.points.sort(key=lambda p: p[0])
            self.active_point = self.points.index((data_x, data_y))
            
            self.draw_curve()
            self.update_live_preview()

    def on_release(self, event):
        self.active_point = None
    
    def update_live_preview(self):
        self.on_update(self.points)
        
    def apply_and_close(self):
        self.on_apply(self.points)

class AdjustmentsPanel(ttk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, padding=5)
        self.controller = controller
        effects_frame = ttk.LabelFrame(self, text="Standard Adjustments", padding=5)
        effects_frame.pack(fill=tk.X, expand=True)
        effect_options = ["Brightness", "Contrast", "Sharpen", "Blur", "Grayscale"]
        self.effect_menu = ttk.OptionMenu(effects_frame, self.controller.effect_var, effect_options[0], *effect_options, command=self.controller.update_slider)
        self.effect_menu.pack(fill=tk.X, pady=5)
        self.strength_frame = ttk.Frame(effects_frame)
        self.strength_frame.pack(fill=tk.X, expand=True)
        ttk.Label(self.strength_frame, text="Strength:").pack(pady=(10,0), anchor="w")
        self.scale = tk.Scale(self.strength_frame, from_=0, to=2, orient=tk.HORIZONTAL, variable=self.controller.scale_var, resolution=0.01)
        self.scale.pack(pady=5, fill=tk.X)
        self.scale.bind("<ButtonRelease-1>", self.controller.apply_effect)
        
        self.color_balance_frame = ttk.Frame(effects_frame)
        self.controller.cb_vars = {'shadows': {'r':tk.DoubleVar(),'g':tk.DoubleVar(),'b':tk.DoubleVar()},'midtones': {'r':tk.DoubleVar(),'g':tk.DoubleVar(),'b':tk.DoubleVar()},'highlights': {'r':tk.DoubleVar(),'g':tk.DoubleVar(),'b':tk.DoubleVar()}}
        for name, var_dict in self.controller.cb_vars.items():
            group = ttk.LabelFrame(self.color_balance_frame, text=name.title(), padding=5)
            group.pack(fill=tk.X, pady=2)
            for i, c in enumerate(['Red', 'Green', 'Blue']):
                ttk.Label(group, text=c).grid(row=i, column=0, sticky="w", padx=5)
                slider = ttk.Scale(group, from_=-100, to=100, orient="horizontal", variable=var_dict[c[0].lower()])
                slider.bind("<ButtonRelease-1>", self.controller.apply_color_balance_effect)
                slider.grid(row=i, column=1, sticky="ew")
            group.grid_columnconfigure(1, weight=1)
        
        advanced_frame = ttk.LabelFrame(self, text="Advanced Adjustments", padding=5)
        advanced_frame.pack(fill=tk.X, expand=True, pady=(10,0))
        ttk.Button(advanced_frame, text="Curves...", command=self.controller.open_curves_editor).pack(fill=tk.X, pady=2)
        ttk.Button(advanced_frame, text="Histogram Equalization", command=lambda: controller.apply_filter('equalize')).pack(fill=tk.X, pady=2)

class ToolsPanel(ttk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, padding=5)
        transform_frame = ttk.LabelFrame(self, text="Transform", padding=5)
        transform_frame.pack(fill=tk.X, expand=True)
        rotate_frame = ttk.Frame(transform_frame); rotate_frame.pack(fill=tk.X, pady=2)
        ttk.Button(rotate_frame, text="Rotate CW", command=controller.rotate_cw).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0,1))
        ttk.Button(rotate_frame, text="Rotate CCW", command=controller.rotate_ccw).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(1,0))
        flip_frame = ttk.Frame(transform_frame); flip_frame.pack(fill=tk.X, pady=2)
        ttk.Button(flip_frame, text="Flip Horizontal", command=controller.flip_horizontal).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0,1))
        ttk.Button(flip_frame, text="Flip Vertical", command=controller.flip_vertical).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(1,0))
        other_tools_frame = ttk.LabelFrame(self, text="Other Tools", padding=5)
        other_tools_frame.pack(fill=tk.X, expand=True, pady=(10,0))
        ttk.Button(other_tools_frame, text="Crop Image", command=controller.toggle_crop_mode).pack(fill=tk.X, pady=2)
        ttk.Button(other_tools_frame, text="Resize/Upscale...", command=controller.simple_upscale_image).pack(fill=tk.X, pady=2)
        
        creative_tools_frame = ttk.LabelFrame(self, text="Creative Tools", padding=5)
        creative_tools_frame.pack(fill=tk.X, expand=True, pady=(10,0))
        ttk.Button(creative_tools_frame, text="Add Text/Watermark...", command=controller.add_text_dialog).pack(fill=tk.X, pady=2)
        
        analysis_tools_frame = ttk.LabelFrame(self, text="Analysis", padding=5)
        analysis_tools_frame.pack(fill=tk.X, expand=True, pady=(10,0))
        ttk.Button(analysis_tools_frame, text="Color Picker (Eyedropper)", command=controller.toggle_picker_mode).pack(fill=tk.X, pady=2)
        ttk.Button(analysis_tools_frame, text="Show Histogram", command=controller.show_histogram).pack(fill=tk.X, pady=2)

class FiltersPanel(ttk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, padding=5); self.controller = controller
        filter_frame = ttk.LabelFrame(self, text="Creative Filters", padding=5); filter_frame.pack(fill=tk.X, expand=True)
        ttk.Button(filter_frame, text="Sepia", command=lambda: controller.apply_filter('sepia')).pack(fill=tk.X, pady=2)
        ttk.Button(filter_frame, text="Vignette", command=lambda: controller.apply_filter('vignette')).pack(fill=tk.X, pady=2)
        ttk.Button(filter_frame, text="Invert Colors", command=lambda: controller.apply_filter('invert')).pack(fill=tk.X, pady=2)
        ttk.Button(filter_frame, text="Solarize", command=lambda: controller.apply_filter('solarize')).pack(fill=tk.X, pady=2)
        ttk.Button(filter_frame, text="Emboss", command=lambda: controller.apply_filter('emboss')).pack(fill=tk.X, pady=2)
        ttk.Button(filter_frame, text="Edge Enhance", command=lambda: controller.apply_filter('edge_enhance')).pack(fill=tk.X, pady=2)
        ttk.Button(filter_frame, text="Find Edges", command=lambda: controller.apply_filter('find_edges')).pack(fill=tk.X, pady=2)
        ttk.Button(filter_frame, text="Contour", command=lambda: controller.apply_filter('contour')).pack(fill=tk.X, pady=2)
        ttk.Button(filter_frame, text="Detail", command=lambda: controller.apply_filter('detail')).pack(fill=tk.X, pady=2)
        ttk.Button(filter_frame, text="Smooth", command=lambda: controller.apply_filter('smooth')).pack(fill=tk.X, pady=2)
        ttk.Separator(filter_frame, orient='horizontal').pack(fill='x', pady=5)
        ttk.Button(filter_frame, text="Posterize...", command=lambda: controller.apply_filter('posterize_dialog')).pack(fill=tk.X, pady=2)
        ttk.Button(filter_frame, text="Reduce Colors (Quantize)...", command=lambda: controller.apply_filter('quantize_dialog')).pack(fill=tk.X, pady=2)
        ttk.Button(filter_frame, text="Unsharp Mask...", command=lambda: controller.apply_filter('unsharp_mask_dialog')).pack(fill=tk.X, pady=2)
        
class ImageEditorApp:
    def __init__(self, root):
        self.root = root; self.root.title("Advanced Image Editor"); self.root.option_add("*tearOff", tk.FALSE)
        sv_ttk.set_theme("dark") # Use a modern dark theme
        try: self.root.state('zoomed')
        except tk.TclError: self.root.attributes('-zoomed', True)
        self.root.minsize(1024, 768)
        self.original_image, self.edited_image, self.preview_image, self.displayed_image_tk = None, None, None, None
        self.history = []
        self.in_crop_mode, self.in_picker_mode, self.is_loading_image = False, False, False
        self.crop_rect, self.crop_start_x, self.crop_start_y = None, 0, 0
        self.active_thread, self.toolbar_icons, self.zoom_level = None, {}, 1.0
        self.effect_var, self.scale_var, self.aspect_ratio_var = tk.StringVar(value="Brightness"), tk.DoubleVar(value=1.0), tk.StringVar()
        self.status_var, self.dimensions_var, self.cb_vars = tk.StringVar(value=" Welcome!"), tk.StringVar(), {}
        self.base_path = Path(__file__).parent
        self.create_menu(); self.create_widgets(); self.bind_shortcuts(); self.update_status("Ready")

    def create_widgets(self):
        self.control_frame = ttk.Frame(self.root, width=300, padding=10); self.control_frame.pack(side=tk.RIGHT, fill=tk.Y, expand=False); self.control_frame.pack_propagate(False)
        main_area = ttk.Frame(self.root); main_area.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        toolbar = ttk.Frame(main_area); toolbar.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(10,0))
        self.create_toolbar_buttons(toolbar)
        image_frame = ttk.Frame(main_area); image_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.progress_bar = ttk.Progressbar(image_frame, orient=tk.HORIZONTAL, length=100, mode='determinate'); self.progress_bar.pack(side=tk.BOTTOM, fill=tk.X, pady=(0, 5)); self.progress_bar.pack_forget()
        self.canvas = tk.Canvas(image_frame, background="gray", highlightthickness=0); self.canvas.pack(fill=tk.BOTH, expand=True)
        status_bar = ttk.Frame(main_area); status_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0,10))
        ttk.Label(status_bar, textvariable=self.status_var).pack(side=tk.LEFT)
        ttk.Label(status_bar, textvariable=self.dimensions_var).pack(side=tk.RIGHT)
        history_frame = ttk.LabelFrame(self.control_frame, text="History", padding=5); history_frame.pack(fill=tk.X, padx=5, pady=5)
        self.undo_button = ttk.Button(history_frame, text="Undo Last Action", command=self.undo_action); self.undo_button.pack(fill=tk.X)
        self.reset_button = ttk.Button(history_frame, text="Reset to Original", command=self.reset_image); self.reset_button.pack(fill=tk.X, pady=2)
        notebook = ttk.Notebook(self.control_frame, padding=5); notebook.pack(fill=tk.BOTH, expand=True)
        self.adjustments_panel = AdjustmentsPanel(notebook, self); self.tools_panel = ToolsPanel(notebook, self); self.filters_panel = FiltersPanel(notebook, self)
        notebook.add(self.adjustments_panel, text='Adjust'); notebook.add(self.tools_panel, text='Tools'); notebook.add(self.filters_panel, text='Filters')
        self.crop_controls_frame = self.create_crop_controls()
        self.canvas.bind("<MouseWheel>", self.zoom); self.canvas.bind("<ButtonPress-2>", self.pan_start); self.canvas.bind("<B2-Motion>", self.pan_move)
        self.toggle_all_controls(tk.DISABLED)
    
    def apply_effect(self, event=None):
        if not self.edited_image: return
        effect = self.effect_var.get()
        if effect == "Color Balance":
            self.apply_color_balance_effect()
        else:
            self.update_status(f"Applying {effect}...")
            factor = self.scale_var.get()
            def task():
                new_image = ImageProcessor.apply_effect(self.edited_image.copy(), effect, factor)
                self.root.after(0, lambda: self.update_edited_image(new_image))
                self.root.after(0, lambda: self.update_status(f"{effect} applied"))
            threading.Thread(target=task, daemon=True).start()

    def apply_color_balance_effect(self, event=None):
        if not self.edited_image: return
        self.update_status("Applying Color Balance...")
        adjustments = {key: (v['r'].get(), v['g'].get(), v['b'].get()) for key, v in self.cb_vars.items()}
        def task():
            new_image = ImageProcessor.apply_color_balance(self.edited_image.copy(), adjustments)
            self.root.after(0, lambda: self.update_edited_image(new_image))
            self.root.after(0, lambda: self.update_status("Color Balance applied"))
        threading.Thread(target=task, daemon=True).start()

    def apply_filter(self, filter_name):
        if not self.edited_image: return
        self.update_status(f"Applying {filter_name.replace('_dialog','')} filter...")
        
        # All dialog calls must be on the main thread
        if filter_name == 'posterize_dialog':
            levels = simpledialog.askinteger("Posterize", "Enter color levels (1-8):", minvalue=1, maxvalue=8, initialvalue=4)
            if levels:
                def task():
                    new_image = ImageProcessor.apply_posterize(self.edited_image.copy(), bits=levels)
                    self.root.after(0, lambda: self.update_edited_image(new_image))
                    self.root.after(0, lambda: self.update_status("Posterize applied"))
                threading.Thread(target=task, daemon=True).start()
        elif filter_name == 'quantize_dialog':
            colors = simpledialog.askinteger("Reduce Colors", "Enter number of colors (2-256):", minvalue=2, maxvalue=256, initialvalue=64)
            if colors:
                def task():
                    new_image = ImageProcessor.apply_quantize(self.edited_image.copy(), colors=colors)
                    self.root.after(0, lambda: self.update_edited_image(new_image))
                    self.root.after(0, lambda: self.update_status("Color reduction applied"))
                threading.Thread(target=task, daemon=True).start()
        elif filter_name == 'unsharp_mask_dialog':
            params = self.open_unsharp_mask_dialog()
            if params:
                def task():
                    new_image = ImageProcessor.apply_unsharp_mask(self.edited_image.copy(), **params)
                    self.root.after(0, lambda: self.update_edited_image(new_image))
                    self.root.after(0, lambda: self.update_status("Unsharp mask applied"))
                threading.Thread(target=task, daemon=True).start()
        else:
            # Generic filters that don't need user input
            def task():
                new_image = self.edited_image.copy()
                if filter_name == 'sepia': new_image = ImageProcessor.apply_sepia(new_image)
                elif filter_name == 'vignette': new_image = ImageProcessor.apply_vignette(new_image)
                elif filter_name == 'invert': new_image = ImageProcessor.apply_invert(new_image)
                elif filter_name == 'solarize': new_image = ImageProcessor.apply_solarize(new_image)
                elif filter_name == 'emboss': new_image = ImageProcessor.apply_emboss(new_image)
                elif filter_name == 'edge_enhance': new_image = ImageProcessor.apply_edge_enhance(new_image)
                elif filter_name == 'find_edges': new_image = ImageProcessor.apply_find_edges(new_image)
                elif filter_name == 'contour': new_image = ImageProcessor.apply_contour(new_image)
                elif filter_name == 'detail': new_image = ImageProcessor.apply_detail(new_image)
                elif filter_name == 'smooth': new_image = ImageProcessor.apply_smooth(new_image)
                elif filter_name == 'equalize': new_image = ImageProcessor.equalize_histogram(new_image)
                
                self.root.after(0, lambda: self.update_edited_image(new_image))
                self.root.after(0, lambda: self.update_status(f"{filter_name.replace('_dialog', '').title()} filter applied"))
            
            threading.Thread(target=task, daemon=True).start()

    def open_unsharp_mask_dialog(self):
        dialog = tk.Toplevel(self.root); dialog.title("Unsharp Mask"); dialog.transient(self.root); dialog.grab_set(); result = {}
        radius_var, percent_var, threshold_var = tk.DoubleVar(value=2.0), tk.IntVar(value=150), tk.IntVar(value=3)
        def create_slider(parent, text, var, from_, to, is_double=False):
            frame = ttk.Frame(parent); frame.pack(fill=tk.X, padx=10, pady=5); ttk.Label(frame, text=text, width=10).pack(side=tk.LEFT); scale = ttk.Scale(frame, from_=from_, to=to, variable=var, orient='horizontal'); scale.pack(fill=tk.X, expand=True); entry = ttk.Entry(frame, textvariable=var, width=5); entry.pack(side=tk.RIGHT)
            if is_double: var.trace_add("write", lambda *args: var.set(round(var.get(), 1)))
        create_slider(dialog, "Radius", radius_var, 0, 50, is_double=True); create_slider(dialog, "Percent", percent_var, 0, 300); create_slider(dialog, "Threshold", threshold_var, 0, 255)
        def apply_and_close(): result['radius'] = radius_var.get(); result['percent'] = percent_var.get(); result['threshold'] = threshold_var.get(); dialog.destroy()
        btn_frame = ttk.Frame(dialog); btn_frame.pack(pady=10); ttk.Button(btn_frame, text="Apply", command=apply_and_close).pack(side=tk.LEFT, padx=5); ttk.Button(btn_frame, text="Cancel", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        self.root.wait_window(dialog); return result

    def open_curves_editor(self):
        if not self.edited_image: return
        dialog = Toplevel(self.root)
        dialog.title("Curves Adjustment")
        dialog.transient(self.root)
        dialog.grab_set()
        
        def update_preview(points):
            self.preview_image = ImageProcessor.apply_curves(self.edited_image.copy(), points)
            self.display_image(self.preview_image)
        
        def apply_curves_and_close(points):
            final_image = ImageProcessor.apply_curves(self.edited_image.copy(), points)
            self.update_edited_image(final_image)
            self.update_status("Curves adjustment applied")
            self.preview_image = None
            dialog.destroy()
        
        CurveEditor(dialog, self.edited_image, update_preview, apply_curves_and_close)
        
        self.root.wait_window(dialog)
        self.display_image(self.edited_image)

    def add_text_dialog(self):
        if not self.edited_image: return
        dialog = Toplevel(self.root); dialog.title("Add Text"); dialog.transient(self.root); dialog.grab_set()
        
        text_var = tk.StringVar(); font_size_var = tk.IntVar(value=40)
        color = "#FFFFFF"
        
        def pick_color():
            nonlocal color
            picked_color = colorchooser.askcolor(title="Select Text Color")
            if picked_color: color = picked_color[1]
        
        def apply_text():
            text = text_var.get()
            if not text: return
            new_image = ImageProcessor.apply_text(
                self.edited_image.copy(),
                text,
                (20, 20),
                'arial.ttf',
                font_size_var.get(),
                color
            )
            self.update_edited_image(new_image)
            dialog.destroy()
            
        ttk.Label(dialog, text="Text:").pack(pady=5); ttk.Entry(dialog, textvariable=text_var, width=50).pack(pady=5)
        ttk.Label(dialog, text="Font Size:").pack(pady=5); ttk.Scale(dialog, from_=10, to=200, variable=font_size_var).pack(fill=tk.X, padx=10)
        btn_frame = ttk.Frame(dialog); btn_frame.pack(pady=10); ttk.Button(btn_frame, text="Select Color", command=pick_color).pack(side=tk.LEFT, padx=5); ttk.Button(btn_frame, text="Apply", command=apply_text).pack(side=tk.LEFT, padx=5); ttk.Button(btn_frame, text="Cancel", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
    
    def create_toolbar_buttons(self, parent):
        buttons = {'Open': {'file': 'open.png', 'command': self.open_image}, 'Save': {'file': 'save.png', 'command': self.save_image}, 'Undo': {'file': 'undo.png', 'command': self.undo_action}, 'Reset': {'file': 'reset.png', 'command': self.reset_image}, 'Zoom In': {'file': 'zoom-in.png', 'command': lambda: self.zoom(1.25)}, 'Zoom Out': {'file': 'zoom-out.png', 'command': lambda: self.zoom(0.8)}, 'Fit': {'file': 'fit-screen.png', 'command': self.fit_to_screen}}
        for name, data in buttons.items():
            try:
                icon_path = self.base_path / "icons" / data['file']; img = Image.open(icon_path).resize((24, 24), Image.Resampling.LANCZOS); photo_img = ImageTk.PhotoImage(img); self.toolbar_icons[name] = photo_img; btn = ttk.Button(parent, text=name, image=photo_img, compound=tk.LEFT, command=data['command']); btn.pack(side=tk.LEFT, padx=5, pady=5)
            except Exception: btn = ttk.Button(parent, text=name, command=data['command']); btn.pack(side=tk.LEFT, padx=5, pady=5)
            if name == 'Save': self.save_button_toolbar = btn
            if name == 'Undo': self.undo_button_toolbar = btn
            if name == 'Reset': self.reset_button_toolbar = btn
            if name == 'Zoom In': self.zoom_in_button = btn
            if name == 'Zoom Out': self.zoom_out_button = btn
            if name == 'Fit': self.fit_button = btn
            if name != 'Open': btn.config(state=tk.DISABLED)
    def update_slider(self, event=None):
        self.display_image(self.edited_image); self.preview_image = None; effect = self.effect_var.get(); strength_frame = self.adjustments_panel.strength_frame; cb_frame = self.adjustments_panel.color_balance_frame
        if effect == "Color Balance": strength_frame.pack_forget(); cb_frame.pack(fill=tk.X, expand=True, pady=(10, 0))
        else:
            cb_frame.pack_forget(); strength_frame.pack(fill=tk.X, expand=True); scale = self.adjustments_panel.scale
            if effect in ["Brightness", "Contrast", "Sharpen"]: scale.config(from_=0.0, to=2.0); self.scale_var.set(1.0); scale.config(state=tk.NORMAL)
            elif effect == "Blur": scale.config(from_=0.0, to=20.0); self.scale_var.set(0.0); scale.config(state=tk.NORMAL)
            elif effect == "Grayscale": scale.config(state=tk.DISABLED)
    def update_status(self, text): self.status_var.set(f" {text}")
    def create_crop_controls(self):
        frame=ttk.LabelFrame(self.control_frame,text="Cropping",padding=5);ttk.Label(frame,text="Aspect Ratio:").pack(fill=tk.X);ratios=["Freeform","1:1","4:3","3:2","16:9"];ttk.OptionMenu(frame,self.aspect_ratio_var,ratios[0],*ratios).pack(fill=tk.X,pady=(0,5));button_frame=ttk.Frame(frame);button_frame.pack(fill=tk.X);ttk.Button(button_frame,text="Confirm Crop",command=self.confirm_crop).pack(side=tk.LEFT,expand=True,fill=tk.X,padx=2);ttk.Button(button_frame,text="Cancel",command=self.toggle_crop_mode).pack(side=tk.LEFT,expand=True,fill=tk.X,padx=2);return frame
    def toggle_all_controls(self,state):
        panels_to_check=[self.adjustments_panel,self.tools_panel, self.filters_panel, self.undo_button.master]
        for panel in panels_to_check:self.toggle_all_controls_recursive(panel,state)
        try:
            for btn in [self.save_button_toolbar, self.undo_button_toolbar, self.reset_button_toolbar, self.zoom_in_button, self.zoom_out_button, self.fit_button]: btn.config(state=state)
        except AttributeError:pass
        if state==tk.NORMAL and not self.history:
            self.undo_button.config(state=tk.DISABLED)
            try:self.undo_button_toolbar.config(state=tk.DISABLED)
            except AttributeError:pass
    def toggle_all_controls_recursive(self,parent,state):
        for widget in parent.winfo_children():
            if isinstance(widget,(ttk.Frame,ttk.LabelFrame,tk.Frame)):self.toggle_all_controls_recursive(widget,state)
            else:
                try:widget.config(state=state)
                except tk.TclError:pass
    def bind_shortcuts(self): self.root.bind("<Control-o>",lambda e:self.open_image());self.root.bind("<Control-s>",lambda e:self.save_image());self.root.bind("<Control-z>",lambda e:self.undo_action());self.root.bind("<Configure>",self.on_resize)
    def display_image(self,image_to_display=None):
        if image_to_display is None:
            if self.edited_image is None: return
            image_to_display = self.edited_image
        canvas_width, canvas_height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if canvas_width <= 1 or canvas_height <= 1: self.root.after(100, self.display_image); return
        self.canvas.delete("all"); zoomed_width,zoomed_height = int(self.original_image.width * self.zoom_level), int(self.original_image.height * self.zoom_level)
        if zoomed_width > 0 and zoomed_height > 0:
            display_img = image_to_display.resize((zoomed_width, zoomed_height), Image.Resampling.LANCZOS); self.displayed_image_tk = ImageTk.PhotoImage(display_img); self.canvas.create_image(canvas_width/2, canvas_height/2, anchor=tk.CENTER, image=self.displayed_image_tk)
        self.update_status(f"Ready | Zoom: {self.zoom_level:.2%}")
    def fit_to_screen(self):
        if not self.edited_image: return
        canvas_width, canvas_height = self.canvas.winfo_width(), self.canvas.winfo_height(); img_width, img_height = self.original_image.size; w_ratio, h_ratio = canvas_width / img_width, canvas_height / img_height; self.zoom_level = min(w_ratio, h_ratio); self.display_image()
    def zoom(self,event_or_factor):
        if not self.edited_image: return
        factor = event_or_factor if isinstance(event_or_factor, float) else (1.25 if event_or_factor.delta > 0 else 0.8); self.zoom_level *= factor; self.zoom_level = max(0.1, min(self.zoom_level, 10.0)); self.display_image()
    def pan_start(self,event): self.canvas.scan_mark(event.x, event.y)
    def pan_move(self,event): self.canvas.scan_dragto(event.x, event.y, gain=1)
    def on_resize(self,event):
        if self.is_loading_image or not self.edited_image:return
        self.fit_to_screen()
    def update_edited_image(self,new_image): self.history.append(self.edited_image.copy());self.edited_image=new_image;self.display_image();self.undo_button.config(state=tk.NORMAL);self.undo_button_toolbar.config(state=tk.NORMAL);self.preview_image=None
    def undo_action(self):
        if self.history:self.edited_image=self.history.pop();self.display_image();self.update_status("Undo successful")
        if not self.history:self.undo_button.config(state=tk.DISABLED);self.undo_button_toolbar.config(state=tk.DISABLED)
    def reset_image(self):
        if self.original_image:self.edited_image=self.original_image.copy();self.history=[];self.fit_to_screen();self.undo_button.config(state=tk.DISABLED);self.undo_button_toolbar.config(state=tk.DISABLED);self.reset_button_toolbar.config(state=tk.DISABLED);self.update_status("Image reset to original")
    def create_menu(self):
        menu_bar=tk.Menu(self.root);self.file_menu=tk.Menu(menu_bar,tearoff=0);self.file_menu.add_command(label="Open Image",command=self.open_image,accelerator="Ctrl+O");self.file_menu.add_command(label="Save As...",command=self.save_image,state=tk.DISABLED,accelerator="Ctrl+S");self.file_menu.add_separator();self.file_menu.add_command(label="Exit",command=self.root.quit);self.edit_menu=tk.Menu(menu_bar,tearoff=0);self.edit_menu.add_command(label="Undo",command=self.undo_action,accelerator="Ctrl+Z");menu_bar.add_cascade(label="File",menu=self.file_menu);menu_bar.add_cascade(label="Edit",menu=self.edit_menu);self.root.config(menu=menu_bar)
    def open_image(self):
        file_path=filedialog.askopenfilename(filetypes=[("Image Files","*.jpg;*.jpeg;*.png;*.bmp")]);
        if not file_path:return
        try:
            self.is_loading_image=True;self.original_image=Image.open(file_path).convert("RGB");self.edited_image=self.original_image.copy();self.history=[];self.root.update_idletasks();self.fit_to_screen();self.file_menu.entryconfig("Save As...",state=tk.NORMAL);self.toggle_all_controls(tk.NORMAL)
            if self.in_crop_mode:self.toggle_crop_mode()
            self.dimensions_var.set(f"{self.original_image.width} x {self.original_image.height} px"); self.update_status(f"Image '{file_path.split('/')[-1]}' loaded");self.is_loading_image=False; self.reset_button_toolbar.config(state=tk.NORMAL)
        except Exception as e:messagebox.showerror("Error",f"Failed to open image file.\n{e}");self.is_loading_image=False
    def save_image(self):
        if not self.edited_image:return
        save_path=filedialog.asksaveasfilename(defaultextension=".jpg",filetypes=[("JPEG","*.jpg"),("PNG","*.png")]);
        if save_path:self.edited_image.save(save_path);self.update_status(f"Image saved to {save_path.split('/')[-1]}")
    def rotate_cw(self):
        if self.edited_image:self.update_edited_image(ImageProcessor.rotate(self.edited_image,-90))
    def rotate_ccw(self):
        if self.edited_image:self.update_edited_image(ImageProcessor.rotate(self.edited_image,90))
    def flip_horizontal(self):
        if self.edited_image:self.update_edited_image(ImageProcessor.flip(self.edited_image,'h'))
    def flip_vertical(self):
        if self.edited_image:self.update_edited_image(ImageProcessor.flip(self.edited_image,'v'))
    def simple_upscale_image(self):
        if not self.edited_image:return
        factor=simpledialog.askfloat("Resize/Upscale","Enter scale factor:",minvalue=0.1)
        if factor:self.update_edited_image(ImageProcessor.resize(self.edited_image,factor))
    def toggle_crop_mode(self):
        if not self.original_image:return
        self.in_crop_mode=not self.in_crop_mode
        if self.in_crop_mode:
            self.toggle_all_controls(tk.DISABLED);self.crop_controls_frame.pack(fill=tk.X,padx=5,pady=5);self.canvas.config(cursor="crosshair");self.canvas.bind("<ButtonPress-1>",self.on_crop_start);self.canvas.bind("<B1-Motion>",self.on_crop_drag)
        else:
            self.crop_controls_frame.pack_forget();self.toggle_all_controls(tk.NORMAL);self.canvas.config(cursor="");
            if self.crop_rect:self.canvas.delete(self.crop_rect);self.crop_rect=None
            self.canvas.unbind("<ButtonPress-1>");self.canvas.unbind("<B1-Motion>")
    def on_crop_start(self,event):
        self.crop_start_x,self.crop_start_y=self.canvas.canvasx(event.x),self.canvas.canvasy(event.y)
        if self.crop_rect:self.canvas.delete(self.crop_rect)
        self.crop_rect=self.canvas.create_rectangle(self.crop_start_x,self.crop_start_y,self.crop_start_x,self.crop_start_y,outline='white',dash=(10,5),width=2)
    def on_crop_drag(self,event):
        if not self.crop_rect:return
        crop_end_x,crop_end_y=self.canvas.canvasx(event.x),self.canvas.canvasy(event.y);ratio_str=self.aspect_ratio_var.get()
        if ratio_str!="Freeform":
            try:
                w_ratio,h_ratio=map(int,ratio_str.split(':'));target_ratio=w_ratio/h_ratio;raw_width=abs(crop_end_x-self.crop_start_x);raw_height=abs(crop_end_y-self.crop_start_y)
                if raw_height==0:return
                dir_x,dir_y=(1 if crop_end_x>self.crop_start_x else -1),(1 if crop_end_y>self.crop_start_y else -1)
                if raw_width/raw_height>target_ratio:crop_end_x=self.crop_start_x+(raw_height*target_ratio)*dir_x
                else:crop_end_y=self.crop_start_y+(raw_width/target_ratio)*dir_y
            except(ValueError,ZeroDivisionError):pass
        self.canvas.coords(self.crop_rect,self.crop_start_x,self.crop_start_y,crop_end_x,crop_end_y)
    def confirm_crop(self):
        if not self.crop_rect:self.toggle_crop_mode();return
        coords=self.canvas.coords(self.crop_rect);box=(min(coords[0],coords[2]),min(coords[1],coords[3]),max(coords[0],coords[2]),max(coords[1],coords[3]))
        if abs(box[0]-box[2])<1 or abs(box[1]-box[3])<1:self.toggle_crop_mode();return
        canvas_img_width=self.displayed_image_tk.width();original_width=self.edited_image.width;scale=original_width/canvas_img_width;img_x=(self.canvas.winfo_width()-canvas_img_width)/2;img_y=(self.canvas.winfo_height()-self.displayed_image_tk.height())/2;box=(box[0]-img_x,box[1]-img_y,box[2]-img_x,box[3]-img_y);original_box=tuple(int(c*scale)for c in box);self.update_edited_image(ImageProcessor.crop(self.edited_image,original_box));self.toggle_crop_mode()
    def toggle_picker_mode(self):
        if not self.edited_image: return
        self.in_picker_mode = not self.in_picker_mode
        if self.in_picker_mode:
            self.canvas.config(cursor="crosshair"); self.canvas.bind("<ButtonPress-1>", self.on_pixel_click); self.update_status("Color Picker Active: Click on image")
        else:
            self.canvas.config(cursor=""); self.canvas.unbind("<ButtonPress-1>"); self.update_status("Ready")
    def on_pixel_click(self, event):
        canvas_x, canvas_y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y); canvas_width, canvas_height = self.canvas.winfo_width(), self.canvas.winfo_height()
        zoomed_width, zoomed_height = int(self.original_image.width * self.zoom_level), int(self.original_image.height * self.zoom_level)
        img_x0, img_y0 = (canvas_width - zoomed_width) / 2, (canvas_height - zoomed_height) / 2
        relative_x, relative_y = canvas_x - img_x0, canvas_y - img_y0
        if 0 <= relative_x < zoomed_width and 0 <= relative_y < zoomed_height:
            original_x, original_y = int(relative_x / self.zoom_level), int(relative_y / self.zoom_level)
            rgb = self.edited_image.getpixel((original_x, original_y)); hex_color = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
            info_dialog = tk.Toplevel(self.root); info_dialog.title("Color Info"); info_dialog.transient(self.root); info_dialog.grab_set()
            swatch = tk.Label(info_dialog, background=hex_color, width=10, height=5); swatch.pack(pady=10, padx=20)
            ttk.Label(info_dialog, text=f"HEX: {hex_color}").pack(); ttk.Label(info_dialog, text=f"RGB: {rgb}").pack(pady=(0,10)); ttk.Button(info_dialog, text="Close", command=info_dialog.destroy).pack(pady=5)
        self.toggle_picker_mode()
    def show_histogram(self):
        if not self.edited_image: return
        self.update_status("Generating histogram...")
        
        # Create dialog on the main thread
        dialog = tk.Toplevel(self.root); dialog.title("Image Histogram"); dialog.transient(self.root)

        def task():
            # Perform heavy computation in the background
            fig = plt.figure(figsize=(5, 4)); ax = fig.add_subplot(111); image_data = np.array(self.edited_image)
            colors = ('r', 'g', 'b')
            for i, color in enumerate(colors):
                hist = np.histogram(image_data[:, :, i], bins=256, range=(0,256))[0]
                ax.plot(hist, color=color, alpha=0.7)
            ax.set_title("RGB Color Distribution"); ax.set_xlim([0, 256]); ax.set_ylabel("Pixel Count")
            
            # Use root.after() to safely call a function on the main thread
            self.root.after(0, lambda: self.show_histogram_plot(dialog, fig))
            self.root.after(0, lambda: self.update_status("Ready"))
        
        threading.Thread(target=task, daemon=True).start()
    
    def show_histogram_plot(self, dialog, fig):
        canvas = FigureCanvasTkAgg(fig, master=dialog); canvas.draw(); canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageEditorApp(root)
    root.mainloop()
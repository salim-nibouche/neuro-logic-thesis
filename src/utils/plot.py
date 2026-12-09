
import sys, os

import numpy as np, pandas as pd, re, warnings

from itertools import product
from functools import partial, wraps
from src.utils.math import mod_hash, mod_round, mod_floor, mod_ceil, sci_round, sci_floor, sci_ceil

import bokeh
from bokeh.layouts import gridplot, column, row
from bokeh.models import CustomJS, CustomJSFilter, Select, TextInput, TextAreaInput, Legend, LegendItem
from bokeh.models import ColumnDataSource, CDSView, BooleanFilter, ColorBar
from bokeh.models import OpenURL, TapTool, HoverTool, GroupFilter, BoxZoomTool, ResetTool, WheelZoomTool
from bokeh.plotting import figure
from bokeh.palettes import Spectral6, Category20, Category10, plasma
from bokeh.transform import linear_cmap
from bokeh.models.widgets import DataTable, TableColumn, HTMLTemplateFormatter

from bokeh.io import output_notebook, output_file, push_notebook, show, save, curdoc, reset_output, export_png, export_svg

from bokeh.models import ColorBar, ColumnDataSource, FixedTicker, CategoricalColorMapper, FactorRange, TabPanel, Tabs
from bokeh.models.formatters import CustomJSTickFormatter

from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import scale
from sklearn import manifold, datasets

from ._small_functions_ import iterable, hashable, get_list, list_unique
from ._proxy_.default import Rigid

import subprocess
import webbrowser

#subprocess.Popen(['cd', '..'])
#subprocess.Popen(['python', '-m', 'http.server', '8000'])

_server_ = False

def _set_svg_backend(p):
    if isinstance(p, (bokeh.models.layouts.Row, bokeh.models.layouts.Column)):
        for child in p.children:
            _set_svg_backend(child)
        return
    if isinstance(p,bokeh.models.plots.GridPlot):
        for row in p.children:
            for child in row:
                _set_svg_backend(child)
        return
    try:
        p.output_backend = "svg"
    except:
        pass

_setattr = setattr
def _plot_wrap(fun):
    @wraps(fun)
    def fun_(*args, show=False, setattr=None, **kwargs):
        if isinstance(show, str) and show.endswith('.png'):
            scale_factor = kwargs.pop('scale_factor', 1.)
        p = fun(*args, **kwargs)
        if setattr is not None:
            for attr, val in setattr.items():
                *super_attrs, attr = attr.split('.')
                component = p
                for a in super_attrs:
                    component = getattr(component, a)
                _setattr(component, attr, val)
        if isinstance(show, str):
            if show.endswith('.html'):
                show_html(p, file=show)
            elif show.endswith('.png'):
                export_png(p, filename=show, scale_factor=scale_factor)
            elif show.endswith('.svg'):
                _set_svg_backend(p)
                export_svg(p, filename=show)
            else:
                raise ValueError
        elif show:
            show_notebook(p)
        return p
    return fun_

identity_plot = _plot_wrap(lambda p: p)
row_plot = _plot_wrap(row)
column_plot = _plot_wrap(column)
grid_plot = _plot_wrap(gridplot)
tab_plot = _plot_wrap(lambda **kwargs: Tabs(tabs=[TabPanel(child=p, title=name) for name, p in kwargs.items()]))
lines_plot = _plot_wrap(lambda *args, index=None, **kwargs: LinesPlot(index if index is not None else np.arange(len(args[0])), args, **kwargs).p)
fuzzy_lines_plot = _plot_wrap(lambda *args, index=None, **kwargs: FuzzyLinesPlot(
    index if index is not None else np.arange((args := np.stack(args)).shape[1]), *np.moveaxis(args, 2, 0), **kwargs
).p)
hist_plot = _plot_wrap(lambda x, **kwargs: HistPlot(x, **kwargs).p)
series_plot = _plot_wrap(lambda *args, **kwargs: LinesPlot(args[0].index, [s.loc[args[0].index].values for s in args], **kwargs).p)
matrix_plot = _plot_wrap(lambda m, **kwargs: MatrixPlot(m, **kwargs).p)
scatter_plot = _plot_wrap(lambda m, **kwargs: ScatterPlot(m, **kwargs).p)
box_plot = _plot_wrap(lambda data, **kwargs: BoxPlot(data, **kwargs).p)
bar_plot = _plot_wrap(lambda *data, **kwargs: BarPlot(*data, **kwargs).p)

identity_show = partial(identity_plot, show=True)
row_show = partial(row_plot, show=True)
column_show = partial(column_plot, show=True)
grid_show = partial(grid_plot, show=True)
tab_show = partial(tab_plot, show=True)
lines_show = partial(lines_plot, show=True)
fuzzy_lines_show = partial(fuzzy_lines_plot, show=True)
hist_show = partial(hist_plot, show=True)
series_show = partial(series_plot, show=True)
matrix_show = partial(matrix_plot, show=True)
scatter_show = partial(scatter_plot, show=True)
box_show = partial(box_plot, show=True)
bar_show = partial(bar_plot, show=True)

def show_notebook(p, handle = None, reset = True):
    if reset:
        reset_output()
        output_notebook()
    return show(p, notebook_handle=handle)

def show_html(p, file = 'plot.html'):
    reset_output()
    output_file(file)
    show(p)

def remove_plot_border(p):
    p.toolbar_location = None
    p.min_border_left = 0
    p.min_border_right = 0
    p.min_border_top = 0
    p.min_border_bottom = 0
    return p

def remove_xaxis(p):
    p.xaxis.major_tick_line_color = None
    p.xaxis.minor_tick_line_color = None
    p.xaxis.major_label_text_alpha = 0.
    p.xaxis.major_tick_in = p.xaxis.minor_tick_in = 0
    return p

def remove_yaxis(p):
    p.yaxis.major_tick_line_color = None
    p.yaxis.minor_tick_line_color = None
    p.yaxis.major_label_text_alpha = 0.
    p.yaxis.major_tick_in = p.yaxis.minor_tick_in = 0
    return p

def external_legend(*plots, labels=None, font='Georgia', font_size='12pt', insert_at=None, all_renderers=False, **kwargs):
    if 'height' not in kwargs:
        kwargs['height'] = plots[-1].height
    kwargs.setdefault('width', 100)
    kwargs.setdefault('outline_line_alpha', 0)
    kwargs.setdefault('toolbar_location', None)
    p = figure(**kwargs)
    for _ in [p.grid[0],p.ygrid[0],p.xaxis[0],p.yaxis[0]]:
        _.visible = False
    renderers = (
        [next(iter(plot.renderers)) for plot in plots] if not all_renderers 
        else [r for plot in plots for r in plot.renderers]
    )
    p.renderers += renderers
    if labels is None:
        labels = ['' for _ in renderers]
    p.min_border_left = 0
    p.min_border_right = 0
    p.min_border_top = 0
    p.min_border_bottom = 0
    p.yaxis.major_tick_in = p.yaxis.minor_tick_in = 0
    p.x_range.end = 0
    p.x_range.start = 0
    if insert_at is None:
        p.add_layout(Legend(
            items=[LegendItem(label=name, renderers=[r]) for name, r in zip(labels, renderers)], 
            label_text_font=font, label_text_font_size=font_size
        ), 'right')
        return p
    else:
        plots[insert_at].width += kwargs['width']
        plots[insert_at].add_layout(Legend(
            items=[LegendItem(label=name, renderers=[r]) for name, r in zip(labels, renderers)], 
            label_text_font=font, label_text_font_size=font_size
        ), 'right')

def external_color_bar(min, max, **kwargs):
    kwargs.setdefault('width', 50)
    kwargs.setdefault('height', 400)
    p = matrix_plot([[0, 0]], min=min, max=max, plot_dims=[kwargs.pop('height'), kwargs.pop('width')], **kwargs)
    for _ in [p.grid[0],p.ygrid[0],p.xaxis[0],p.yaxis[0]]:
        _.visible = False
    p.toolbar_location = None
    p.outline_line_alpha = 0
    p.min_border_left = 0
    p.min_border_right = 0
    p.min_border_top = 0
    p.min_border_bottom = 0
    p.yaxis.major_tick_in = p.yaxis.minor_tick_in = 0
    p.x_range.end = 0
    p.x_range.start = 0
    return p

def stack_plots(*plots, axis_font_size='10pt', axis_label_font_size='10pt', title_font_size='14pt', min_border_left=15, remove_axes=(), labels=None, legend_width=None, range=None, **kwargs):
    row = []
    p = plots[0]
    p.toolbar_location = None
    p.axis.major_label_text_font_size = axis_font_size
    row.append(p)
    for p in plots[1:]:
        p.toolbar_location = None
        p.xaxis.major_label_text_font_size = axis_font_size
        p.yaxis.major_tick_line_color = None
        p.yaxis.minor_tick_line_color = None
        p.yaxis.major_label_text_font_size = '1pt'
        p.yaxis.major_label_text_alpha = 0.
        p.min_border_left = min_border_left
        row.append(p)
    for p in plots:
        p.title.text_font_size = title_font_size
        p.axis.axis_label_text_font_size = axis_label_font_size
    if 'x' in remove_axes:
        for p in plots:
            remove_xaxis(p)
    if 'y' in remove_axes:
        for p in plots:
            remove_yaxis(p)
    if labels is not None:
        kwargs = kwargs | dict(labels=labels)
        if legend_width is not None:
            kwargs['width'] = legend_width
        legend = external_legend(*row, **kwargs)
        if legend is not None:
            row.append(legend)
    if range is not None:
        kwargs = kwargs | dict(height=plots[-1].height)
        if legend_width is not None:
            kwargs['width'] = legend_width
        row.append(external_color_bar(*range, **kwargs))
    return grid_plot([row], toolbar_location=None)

class Plot(Rigid):
    """
    Base class for plotting.
    """
    
    def __init__(self, **kwargs):
        
        if 'p' not in kwargs:
            raise TypeError('Missing `p` argument.')
        
        for x,y in kwargs.items():
            setattr(self,x,y)
        
        self.handle = None

        
    def show(self):
        
        show(self.p)

    def show_notebook(self, handle = None, reset = True):
        
        if reset:
            reset_output()
            output_notebook()
        
        self.handle = show(self.p, notebook_handle=handle)
        
    def push_notebook(self):
        
        push_notebook(handle=self.handle)
        
    def show_html(self, file = 'plot.html', server = False, **kwargs):
        
        global _server_
        
        if server:
            self.save(file=file)
            if isinstance(server,bool):
                server = 8000
            if not _server_:
                _server_ = server
                subprocess.Popen(['cd', '..'])
                subprocess.Popen(['python', '-m', 'http.server', str(server)])
            webbrowser.open('http://localhost:%d/'%_server_+file, new='tab')
        else:
            reset_output()
            output_file(file)
            show(self.p)
    
    def save(self, file = 'plot.html'):
    
        save(self.p, file)
    

class DataFramePlot(Plot):
    """
    This class allows to plot a pandas data frame using bokeh.
    """
    
    def __init__(self, df, plot_dims=(400,600), sortable = False, width_dic=None, **kwargs):
        if not isinstance(df.index, pd.core.indexes.range.RangeIndex):
            index_columns = df.index.names if df.index.names != [None] else ['index']
            df = df.reset_index()
        else:
            index_columns = []
        source = ColumnDataSource(df.astype('str'))
        
        if width_dic is None:
            width_dic = {}
        width_dic = {col : ({} if col not in width_dic 
                            else {'width':width_dic[col]}) 
                     for col in df.keys()}
        
        template="""
                    <div style="background:<%= 
                        (function colorfromint(){
                            return("grey")
                            }()) %>; 
                        color: <%= 
                            (function colorfromint(){
                                return('white')
                                }()) %>;"> 
                        <%= value %>
                        </font>
                    </div>
                    """
        index_formatter =  HTMLTemplateFormatter(template=template)
        
        columns  = [TableColumn(field=col, title=col, formatter=index_formatter, **width_dic[col])
                    for col in index_columns]
        columns += [TableColumn(field=col, title=col, **width_dic[col]) 
                    for col in df.columns if col not in index_columns]
        
        data_table = DataTable(source=source, columns=columns,
                               background = 'grey',
                               width=plot_dims[1], height=plot_dims[0],
                               sortable=sortable, **kwargs)
        
        super().__init__(p = data_table, source = source, columns = columns)


def _get_palette_(palette, n):
    
    if isinstance(palette, str):
        if palette.lower() == 'category':
            if n < 3:
                return Category10[3][:n]
            if n <= 10:
                return Category10[n]
            elif n <= 20:
                return Category20[n]
            else:
                start = list(reversed(Category20[20][:n%20]))
                return sum([list(reversed(Category20[20]))]*(n//20), start)
        elif palette.lower() == 'plasma':
            return plasma(n)
    else:
        return palette


def _attr_(name, label):
    return '_%s(%s)'%(name,label)


def _optn_(name, label, tag):
    return '_%s_%s'%(name,label) if label != '<constant>' else '_%s_%s%s'%(name,label,tag)


def _js_attr_(name, label):
    return "'_'+%s+'('+%s+')'"%(name,label)


def _js_optn_(name, label, tag):
    return "(%s == '<constant>') ? ('_'+%s+'_'+%s+%s) : ('_'+%s+'_'+%s)"%(label,name,label,tag,name,label)


def _js_optn_var_(name, label, tag, var):
    return "if (%s == '<constant>') {%s = '_'+%s+'_'+%s+%s;} else {%s = '_'+%s+'_'+%s}"%(label,var,name,label,tag,var,name,label)


def _column_type_(source, col, debug = False):
    types = set(map(type,source.data[col]))
    common_types = set.intersection(*(set(t.mro()) for t in types))
    t = ('int' if int in common_types 
         else 'float' if float in common_types 
         else 'hashable' if all(map(hashable, source.data[col]))
         else None)
    return t

def _process_optn_(name, label, source, source_size,
                   tag = '', override = False,
                   int_func = None, float_func = None, 
                   debug = False):
    
    if int_func is None:
        int_func = lambda x: x
    if float_func is None:
        float_func = lambda x: x
    
    if isinstance(label, str):
        
        if label in source.data.keys():
            
            if _optn_(name,label,tag) in source.data.keys() and not override:
                return label
            
            t = _column_type_(source, label, debug = debug)
            
            if t == 'int':
                source.data[_optn_(name,label,tag)] = int_func(source.data[label])
            
            elif t == 'float':
                values = np.asarray(source.data[label])
                x_max = np.max(values)
                x_min = np.min(values)
                values = (values - x_min) / (x_max - x_min + 1e-10)
                source.data[_optn_(name,label,tag)] = float_func(values)

            elif t == 'hashable':
                values = sorted(set(source.data[label]))
                dic = {x:i for i,x in enumerate(values)}
                col = source.data[label]
                col = (col.map(dic) if isinstance(col, pd.Series)
                      else np.vectorize(dic.get)(col) if isinstance(col, np.ndarray)
                      else [dic[x] for x in col])
                source.data[_optn_(name,label,tag)] = int_func(col)
            
            return label
    
    elif iterable(label):
        
        return [_process_optn_(name, lbl, source, source_size,
                               int_func = int_func, float_func = float_func,
                               tag = tag, override = override, 
                               debug=debug) for lbl in label]
    
    source.data[_optn_(name,'<constant>',tag)] = np.full((source_size,), label)
    
    return '<constant>'


def _optn_int_func_(x):
    x = np.asarray(x)
    xmax = np.max(x)
    xmin = np.min(x)
    x = (x-xmin)/(xmax-xmin+1e-20)
    return (2 * x + 1)/ 3
        
def _optn_float_func_(x):
    x = np.asarray(x)
    return (2 * x + 1)/ 3
        
def _process_color_(color, source, source_size, int_palette = 'Category', 
                    tag = '', override = False,
                    float_palette = 'plasma', float_resolution = 100,
                    debug = False):
    
    def int_func(col):
        
        palette = np.asarray(_get_palette_(int_palette, len(set(col))))
        
        return palette[col]
    
    def float_func(col):
        
        col = (np.clip(col,0,1) * float_resolution).astype('int')
        palette = np.asarray(_get_palette_(float_palette, float_resolution))
        
        return palette[col % len(palette)]
    
    return _process_optn_('color', color, source, source_size,
                   int_func = int_func, float_func = float_func, 
                   tag = tag, override = override, 
                   debug = debug)


class ScatterPlot(Plot):
    """
    This class allows to scatter plot points using bokeh.
    """
    
    @staticmethod
    def _get_xy_(points):
        
        points = np.array(points)
        
        if len(points.shape) == 0:
            x = np.array([points])
            y = np.array([0])
        if len(points.shape) == 1:
            x = points
            y = np.zeros(points.shape)
        elif len(points.shape) == 2:
            x = points
            y = np.zeros(points.shape)
            points = points.reshape(points.shape[:1]+tuple([d for d in points.shape[1:] if d != 1]))
            if points.shape[1] == 0:
                x = np.array([])
                y = np.array([])
            elif points.shape[1] == 1:
                x = points[:,0]
                y = np.zeros((points.shape[0],))
            elif points.shape[1] == 2:
                x = points[:,0]
                y = points[:,1]
            else:
                tsne = manifold.TSNE(n_components=2, init='pca', perplexity=5)
                X = tsne.fit_transform(points)
                x = X[:,0]
                y = X[:,1]
        else:
            raise NotImplementedError
        
        return (x,y)
    
    def __init__(self, points, axes_labels = None, labels=None, color = 'blue', title=None,
            plot_dims=(400,600), alpha = 0.5, glyph='cross'):
        
        x,y = ScatterPlot._get_xy_(points)
        
        if labels is not None and len(labels) != len(x):
            raise ValueError(points, labels)
        
        source = ColumnDataSource(data=dict(x=x,
                                           y=y,
                                           **({'l':[str(label) for label in labels]} 
                                              if labels is not None else {}),
                                           **({'c':list(color)} 
                                              if not isinstance(color, str) and iterable(color) else {})
                                           ))
        
        color = color if 'c' not in source.data.keys() else '_color_'+_process_color_('c', source, None)
        
        if axes_labels is not None:
            x_axis_label,y_axis_label = axes_labels
            axis_label_kwargs = dict(x_axis_label=x_axis_label, y_axis_label=y_axis_label)
        else:
            axis_label_kwargs = {}
        
        if 'c' in source.data.keys() and _column_type_(source, 'c') != 'float':
            legend_kwargs = {'legend_field':'c'} # TODO see also 'legend_group'
        else:
            legend_kwargs = {}
        
        p = figure(height=plot_dims[0], width=plot_dims[1],
                   **axis_label_kwargs,
                   tools="reset,save,pan,wheel_zoom,box_zoom",
                   active_scroll = 'wheel_zoom')
        
        glyph = getattr(p, glyph)(x='x', y='y', source=source, size = 20, alpha = alpha,
                   color = color, **legend_kwargs)
        
        if 'c' in source.data.keys() and not(legend_kwargs):
            palette = plasma(100)
            mapper = linear_cmap(field_name='c', palette=palette ,low=min(source.data['c']) ,high=max(source.data['c']))
            color_bar = ColorBar(color_mapper=mapper['transform'], width=plot_dims[1]//100,  location=(0,0))
            p.add_layout(color_bar, 'right')
        elif legend_kwargs:
            p.legend.orientation = "vertical"
            p.legend.location = "center_right"
        
        tooltips = [('label', '@l')]
        p.add_tools(HoverTool(renderers = [glyph], tooltips=tooltips))
        p.toolbar.active_inspect = None
        
        if title is not None:
            p.title.text = title
        
        super().__init__(p = p, source = source)
        
    def set_points(self, points):
        
        x,y = ScatterPlot._get_xy_(points)
        
        self.source.data['x'] = x
        self.source.data['y'] = y
    
    
#%%

class LinePlot(Plot):
    """
    This class allows to plot a line using bokeh.
    """
    
    def __init__(self, x, y, fillna=None, plot_dims=(400,600), 
                 xlabel=None, ylabel=None, title=None):
        
        if fillna:
            y = np.nan_to_num(y, na=fillna)
        
        source = ColumnDataSource(data=dict(x=list(x),
                                            y = list(y)))
        
        p = figure(height=plot_dims[0], width=plot_dims[1], 
                   tools="reset,save,pan,wheel_zoom,box_zoom",
                   active_scroll = 'wheel_zoom')
        
        p.line(x='x', y='y', source=source)
        
        if xlabel is not None:
            p.xaxis.axis_label = xlabel
        if ylabel is not None:
            p.yaxis.axis_label = ylabel
        if title is not None:
            p.title.text = title
        
        super().__init__(p = p, source = source)

class BarPlot(Plot):
    def __init__(self, *data, width=0.9, plot_dims=(400,600), xlabel=None, ylabel=None, title=None):
        
        if len(data) == 1:
            data = data[0]
            if not hasattr(data, 'items'):
                data = dict(data)
            if isinstance(data, pd.Series):
                keys, values = data.index.tolist(), data.tolist()
            elif isinstance(data, dict):
                keys, values = list(data.keys()), list(data.values())
            else:
                keys, values = map(list, zip(*data.items()))
        else:
            keys, values = map(list, data)
        
        source = ColumnDataSource(data=dict(keys=keys, values=values))
        
        p = figure(
            height=plot_dims[0], width=plot_dims[1], x_range=keys,
            tools="reset,save,pan,wheel_zoom,box_zoom",
            active_scroll = 'wheel_zoom'
        )
        p.vbar(x='keys', top='values', source=source, width=width)
        
        p.xgrid.grid_line_color = None
        p.y_range.start = 0
        if xlabel is not None:
            p.xaxis.axis_label = xlabel
        if ylabel is not None:
            p.yaxis.axis_label = ylabel
        if title is not None:
            p.title.text = title
        
        super().__init__(p=p, source=source)

class BoxPlot(Plot):
    def __init__(self, data, quantile=(0.25, 0.5, 0.75), method='extremum', expectancy=False, plot_dims=(400,600), font_size='16px', xlabel=None, ylabel=None, title=None):
        if isinstance(data, (dict, list, np.ndarray)):
            data = pd.DataFrame(data)
        if not isinstance(data, pd.DataFrame):
            raise TypeError
        if len(data.columns) != 2:
            raise ValueError
        if method not in ('extremum', 'iqr'):
            raise ValueError
        if len(quantile := tuple(quantile)) != 3:
            raise ValueError
        if set(data.keys()) == {'group', 'score'}:
            data = data[['group', 'score']]
        else:
            data = data.copy()
            data.columns = ['group', 'score']
        groups = data.groupby('group')
        q1 = groups.quantile(q=quantile[0])
        q2 = groups.quantile(q=quantile[1])
        q3 = groups.quantile(q=quantile[2])
        index = q1.index
        if method == 'extremum':
            upper = groups.quantile(q=1.00)
            lower = groups.quantile(q=0.00)
            out = None
        else:
            iqr = q3 - q1
            upper = q3 + 1.5 * iqr
            lower = q1 - 1.5 * iqr
            def outliers(group):
                return group[(group.score > upper.at[group.name, 'score']) | (group.score < lower.at[group.name, 'score'])]['score']
            out = groups.apply(outliers).dropna()
            if not out.empty:
                outx = list(out.index.get_level_values(0))
                outy = list(out.values)
            qmax = groups.quantile(q=1.00)
            qmin = groups.quantile(q=0.00)
            upper.score = [min([x,y]) for (x,y) in zip(list(qmax.loc[:,'score']),upper.score)]
            lower.score = [max([x,y]) for (x,y) in zip(list(qmin.loc[:,'score']),lower.score)]
        if expectancy:
            index_ = sum([[(i, 'Q'), (i, 'E')] for i in index], [])
            index_ = pd.MultiIndex.from_tuples(sum([[(i, 'Q'), (i, 'E')] if isinstance(i, str) else [(*i, 'Q'), (*i, 'E')] for i in index], []))
            mean = groups.mean()
            var1 = groups.apply(lambda g: mean.at[g.name, 'score'] - ((g[g <= mean.at[g.name, 'score']] - mean.at[g.name, 'score']) ** 2).mean() ** 0.5)
            var2 = groups.apply(lambda g: mean.at[g.name, 'score'] + ((g[g >= mean.at[g.name, 'score']] - mean.at[g.name, 'score']) ** 2).mean() ** 0.5)
        p = figure(
            height=plot_dims[0], width=plot_dims[1], x_range=FactorRange(*index) if not expectancy else FactorRange(*index_),
            tools="reset,save,pan,wheel_zoom,box_zoom",
            active_scroll = 'wheel_zoom'
        )
        p.segment(index, upper.score, index, q3.score, line_color="black")
        p.segment(index, lower.score, index, q1.score, line_color="black")
        if not expectancy:
            p.vbar(index, 0.7, q2.score, q3.score, fill_color="#E08E79", line_color="black")
            p.vbar(index, 0.7, q1.score, q2.score, fill_color="#3B8686", line_color="black")
        else:
            p.vbar(index_, 1, np.stack([q2.score, mean.score], axis=1).flatten(), np.stack([q3.score, var2.score], axis=1).flatten(), fill_color="#E08E79", line_color="black")
            p.vbar(index_, 1, np.stack([q1.score, var1.score], axis=1).flatten(), np.stack([q2.score, mean.score], axis=1).flatten(), fill_color="#3B8686", line_color="black")
        height = upper.score.max() - lower.score.min()
        p.rect(index, lower.score, 0.2, 0.001 * height, line_color="black")
        p.rect(index, upper.score, 0.2, 0.001 * height, line_color="black")
        if out is not None and not out.empty:
            p.circle(outx, outy, size=6, color="#F38630", fill_alpha=0.6)
        p.xgrid.grid_line_color = None
        p.ygrid.grid_line_color = "white"
        p.grid.grid_line_width = 2
        # p.xaxis.major_label_text_font_size=font_size
        if expectancy:
            p.x_range.factor_padding = 0
            p.x_range.range_padding = 1
            p.x_range.range_padding_units = 'absolute'
        if xlabel is not None:
            p.xaxis.axis_label = xlabel
        if ylabel is not None:
            p.yaxis.axis_label = ylabel
        if title is not None:
            p.title.text = title
        super().__init__(p=p)


class LinesPlot(Plot):
    """
    This class allows to plot multiple lines using bokeh.
    """
    
    def __init__(self, x, y, fillna=None, labels = None, line_width=1, plot_dims=(400,600),
            xlabel=None, ylabel=None, xaxis=None, yaxis=None, xrange=None, yrange=None, title=None, color=None, **kwargs):
        
        
        use_legend = labels is not None
        
        if labels is None:
            labels = list(map(str,range(len(y))))
        
        source = ColumnDataSource(data=dict(
            x=list(x),
            **{'y_'+label:(list(y_) if fillna is None else np.nan_to_num(y_, nan=fillna).tolist()) for label,y_ in zip(labels, y)}
        ))
        
        p = dict(
            height=plot_dims[0], width=plot_dims[1], 
            tools="reset,save,pan,wheel_zoom,box_zoom",
            active_scroll='wheel_zoom'
        ) | kwargs
        if xrange is not None:
            p['x_range'] = xrange
        if yrange is not None:
            p['y_range'] = yrange
        p = figure(**p)
        
        if use_legend:
            p.add_layout(Legend(), 'right')
        
        if color is None:
            color = _get_palette_('category', len(labels))
        
        for c, label in zip(color, labels):
            kwargs = {'legend_label':label} if use_legend else {}
            p.line(
                x='x', y='y_'+label, 
                source=source, 
                line_width=line_width,
                color=c, 
                **kwargs
            )
        
        if use_legend:
            p.legend.click_policy = 'hide'
        
        if xlabel is not None:
            p.xaxis.axis_label = xlabel
        if ylabel is not None:
            p.yaxis.axis_label = ylabel
        if xaxis is not None:
            for key, val in xaxis.items(): 
                setattr(p.xaxis, key, val)
        if yaxis is not None:
            for key, val in yaxis.items(): 
                setattr(p.yaxis, key, val)
        if title is not None:
            p.title.text = title
        
        super().__init__(p=p, source=source, labels=labels, use_legend=use_legend)
    
    def set_xy(self, x, y):
        
        self.source.data['x'] = list(x)
        
        for label,y_ in zip(self.labels, y):
            self.source.data['y_'+label] = list(y_)
        
    def append_xy(self, x, y):
        
        self.source.data['x'] += [x]
        
        for label,y_ in zip(self.labels, y):
            self.source.data['y_'+label] += [y_]


class FuzzyLinesPlot(Plot):
    """
    This class allows to plot multiple lines using bokeh.
    """
    
    def __init__(self, x, y, ylower, yupper, *, fillna=None, labels = None, line_width=1, plot_dims=(400,600),
            xlabel=None, ylabel=None, title=None, color=None):
        
        
        use_legend = labels is not None
        
        if labels is None:
            labels = list(map(str,range(len(y))))
        
        source = ColumnDataSource(data=dict(
            x=list(x),
            **{'y_'+label:(list(y_) if fillna is None else np.nan_to_num(y_, nan=fillna).tolist()) for label,y_ in zip(labels, y)},
            **{'y1_'+label:(list(y_) if fillna is None else np.nan_to_num(y_, nan=fillna).tolist()) for label,y_ in zip(labels, ylower)},
            **{'y2_'+label:(list(y_) if fillna is None else np.nan_to_num(y_, nan=fillna).tolist()) for label,y_ in zip(labels, yupper)}
        ))
        
        p = figure(height=plot_dims[0], width=plot_dims[1], 
                   tools="reset,save,pan,wheel_zoom,box_zoom",
                   active_scroll = 'wheel_zoom')
        
        p.add_layout(Legend(), 'right')
        
        if color is None:
            color = _get_palette_('category', len(labels))
        
        for c, label in zip(color, labels):
            kwargs = {'legend_label':label} if use_legend else {}
            p.line(
                x='x', y='y_'+label, 
                source=source, 
                line_width=line_width,
                color=c, 
                **kwargs
            )
            p.varea(
                x='x', 
                y1='y1_'+label, 
                y2='y2_'+label, 
                source=source, 
                fill_color=c,
                alpha=0.1
            )
        
        if use_legend:
            p.legend.click_policy = 'hide'
        
        if xlabel is not None:
            p.xaxis.axis_label = xlabel
        if ylabel is not None:
            p.yaxis.axis_label = ylabel
        if title is not None:
            p.title.text = title
        
        super().__init__(p=p, source=source, labels=labels, use_legend=use_legend)
    
    def set_xy(self, x, y):
        
        self.source.data['x'] = list(x)
        
        for label,y_ in zip(self.labels, y):
            self.source.data['y_'+label] = list(y_)
        
    def append_xy(self, x, y):
        
        self.source.data['x'] += [x]
        
        for label,y_ in zip(self.labels, y):
            self.source.data['y_'+label] += [y_]


class HistPlot(Plot):
    """
    This class allows to plot a histogram using bokeh.
    """
    
    def __init__(self, a, bins=10, xscale=False, yscale=False, plot_dims=(400,600), 
                 xlabel=None, ylabel=None, title=None, **kwargs):
        
        hist=np.histogram(a, bins=bins, **kwargs)
        
        heights = hist[0]
        edges = hist[1]
        
        if xscale:
            edges = xscale(edges)
        if yscale:
            heights = yscale(heights)
        
        p = figure(height=plot_dims[0], width=plot_dims[1], 
                   tools="reset,save,pan,wheel_zoom,box_zoom",
                   active_scroll = 'wheel_zoom')
        
        p.quad(top=heights, bottom=0, left=edges[:-1], right=edges[1:],
                   fill_color="navy", line_color="white", alpha=0.5)
        
        if xlabel is not None:
            p.xaxis.axis_label = xlabel
        if ylabel is not None:
            p.yaxis.axis_label = ylabel
        if title is not None:
            p.title.text = title
        
        super().__init__(p = p)


min_=min
class MatrixPlot(Plot):
    """
    This class allows to plot a histogram using bokeh.
    """
    
    def __init__(self, a, xindex=None, yindex=None, xlabel=None, ylabel=None, title=None, graph=False, palette='plasma', scale=None, ndigits=2, min=None, max=None, hide_color_bar=False, plot_dims=(400,600)):
        if isinstance(palette, str):
            palette = getattr(bokeh.palettes, palette)
        scale_ = scale
        if scale is None:
            scale = lambda x: x
        if xindex is not None and not isinstance(xindex, tuple):
            xindex = list(map(str,xindex))
        elif isinstance(a, pd.DataFrame):
            xindex = list(map(str,a.keys()))
        if yindex is not None and not isinstance(yindex, tuple):
            yindex = list(map(str,yindex))
        elif isinstance(a, pd.DataFrame):
            yindex = list(map(str,a.index))
        if not isinstance(a, pd.DataFrame):
            a = pd.DataFrame(a)
        if min is None:
            min=a.fillna(np.infty).min().min()
        if max is None:
            max=a.fillna(-np.infty).max().max()
        min, max = min-(max-min)*1e-10, max+(max-min)*1e-10
        with warnings.catch_warnings():
            warnings.simplefilter(action='ignore', category=FutureWarning)
            a[a < min] = min
            a[a > max] = max
            if graph:
                a = a.T
            a = a.applymap(lambda x:round(scale((x-min)/(max-min))*99)+1 if np.isfinite(x) else 0).astype('int').astype('str').values

        index_kwargs={} 
        if xindex is not None:
            index_kwargs['x_range']=xindex
        if yindex is not None:
            index_kwargs['y_range']=yindex

        p = figure(height=plot_dims[0], width=plot_dims[1], **index_kwargs)

        n = int(round(np.log10(max-min)))
        ticks_linspace = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            for i,b in product(range(4), [1,0.5, 0.25, 0.2]):
                try:
                    ticks_linspace = np.arange(mod_ceil(min, b*10**(n-i), -n+i+2) - b*10**(n-i) * 2, mod_floor(max, b*10**(n-i), n+i+2)+b*10**(n-i) * 2, b*10**(n-i))
                except:
                    pass
                if len(ticks_linspace[(ticks_linspace <= max) & (ticks_linspace >= min) ]) >= 10:
                    break
            ticks_linspace = (ticks_linspace-min)/(max-min)
            ticks = np.round(scale(ticks_linspace), 5)
            ticks_labels = map(partial(round, ndigits=int(round(np.log10(max-min)))+5), map(partial(sci_round, ndigits=ndigits),ticks_linspace * (max-min) + min))
            ticks_labels = list(map(lambda x: re.sub('^-0$', '0', re.sub(r'\.?0*$', '', str(x))),ticks_labels))
        ticks_df = pd.DataFrame({'ticks':ticks, 'labels':ticks_labels})
        ticks_idx = [min_(idxs, key=lambda i: abs(ticks_df.loc[i,'ticks']-float(ticks_df.loc[i,'labels']))) 
                     for idxs in ticks_df.groupby('labels').groups.values()]
        ticks = ticks_df['ticks'].loc[ticks_idx].tolist()
        ticks_labels = ticks_df['labels'].loc[ticks_idx].tolist()
        ticker = FixedTicker(ticks=ticks)
        
        tick_code = "if(tick == %s)\n    return %s;"%(repr(ticks[0]), repr(ticks_labels[0]))
        for key,val in zip(ticks[1:], ticks_labels[1:]):
            tick_code += "\nelse if(tick == %s)\n    return %s;"%(repr(key), repr(val))
        formatter = CustomJSTickFormatter(code=tick_code)
        ticks_kwargs = dict(ticker=ticker, formatter=formatter)
        linear_mapper = linear_cmap(field_name='c', palette=palette(100),low=0,high=1)
        
        mapper = CategoricalColorMapper(palette=('grey',)+palette(100), factors=list(map(str,range(101))))
        x0, w = (0, a.shape[1]) if not isinstance(xindex, tuple) else (xindex[0], xindex[1] - xindex[0])
        y0, h = (0, a.shape[0]) if not isinstance(yindex, tuple) else (yindex[0], yindex[1] - yindex[0])
        p.image(image=[a], x=x0, y=y0, dw=w, dh=h, color_mapper=mapper)
        color_bar = ColorBar(color_mapper=linear_mapper['transform'], width=8,  location=(0,0), **ticks_kwargs)
        if not hide_color_bar:
            p.add_layout(color_bar, 'right')
        if xindex is not None and not isinstance(xindex, tuple):
            p.xaxis.major_label_orientation = np.pi/2
        if xlabel is not None:
            p.xaxis.axis_label = xlabel
        if ylabel is not None:
            p.yaxis.axis_label = ylabel
        if title is not None:
            p.title.text = title
        
        super().__init__(p = p, color_bar=color_bar)


class DendrogramPlot(Plot):
    """
    This class allows to plot a dendrogram using bokeh.
    """
    
    def __init__(self, tree, plot_dims=(400,600), title='Dendrogram'):
        
        p = figure(
            height=plot_dims[0], width=plot_dims[1], 
            tools="reset,save,pan,wheel_zoom,box_zoom",
            active_scroll = 'wheel_zoom'
        )
        
        tree = tree.copy()
        loss = tree.p['loss'].prop
        size = tree.p['size'].prop
        tree._tree = {x:tuple(sorted(y,key=lambda node:(loss[node],size[node]))) for x,y in tree._tree.items()}
        leafs = [node for node in tree.depth_first_iterator('pre-order') if not tree.is_inner(node)]
        right = np.cumsum([size[node] for node in leafs])
        left = np.insert(right[:-1], 0, 0)
        leftright = dict(zip(leafs, zip(left,right)))
        def f(parent, *childs):
            return (sum(childs[0])/2, sum(childs[-1])/2) if childs else (parent[0], parent[1]-1)
        leftright = tree.new_property(dic={node:leftright.get(node) for node in tree.nodes()}).cumul(f).prop
        coords = [[*leftright[node], loss[node], 0] for node in tree.depth_first_iterator('pre-order') if size[node]>1]
        coords = np.array(coords)
        
        p.quad(left=coords[:,0], right=coords[:,1], top=coords[:,2], bottom=coords[:,3], fill_color="white")
        
        anomaly = [[*leftright[child], loss[child], loss[node]] for node in tree.inner_nodes() for child in tree[node] if loss[child]>loss[node]]
        if anomaly:
            anomaly = np.array(anomaly)
            p.quad(left=anomaly[:,0], right=anomaly[:,1], top=anomaly[:,2], bottom=anomaly[:,3], fill_color="red", fill_alpha=0.5)
        
        if title is not None:
            p.title.text = title
        p.xaxis[0].formatter.use_scientific = False
        super().__init__(p = p)

class DendrogramPlot2(Plot):
    """
    This class allows to plot a dendrogram using bokeh.
    """
    
    def __init__(self, tree, plot_dims=(400,600), title='Dendrogram'):
        
        p = figure(
            height=plot_dims[0], width=plot_dims[1], 
            tools="reset,save,pan,wheel_zoom,box_zoom",
            active_scroll = 'wheel_zoom'
        )
        
        tree = tree.copy()
        loss = tree.p['loss'].prop
        size = tree.p['size'].prop
        tree._tree = {x:tuple(sorted(y,key=lambda node:(loss[node],size[node]))) for x,y in tree._tree.items()}
        leafs = [node for node in tree.depth_first_iterator('pre-order') if not tree.is_inner(node)]
        right = np.cumsum([size[node] for node in leafs])
        left = np.insert(right[:-1], 0, 0)
        x = dict(zip(leafs, (left+right)/2))
        def f(parent, *childs):
            return (min(childs)+max(childs))/2 if childs else parent
        x = tree.new_property(dic={node:x.get(node) for node in tree.nodes()}).cumul(f).prop
        coords = [[[x[tree[node][0]], loss[node], x[tree[node][-1]], loss[node]]] + [[x[child], loss[child], x[child], loss[node]] for child in tree[node]] for node in tree.depth_first_iterator('pre-order') if tree.is_inner(node)]
        coords = np.concatenate(coords)
    
        p.segment(x0=coords[:,0], y0=coords[:,1], x1=coords[:,2], y1=coords[:,3])
        
        if title is not None:
            p.title.text = title
        
        super().__init__(p = p)


